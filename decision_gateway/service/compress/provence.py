"""Prune state with Provence's question-conditioned token classifier."""

from collections.abc import Iterator
from statistics import fmean
from string import punctuation
from threading import Lock

import tiktoken

from ...models.settings import DEFAULT_PROVENCE_THRESHOLD
from .sentence_budget import select_sentences

MODEL_ID = "naver/provence-reranker-debertav3-v1"
MODEL_REVISION = "ef49e233e3c6e50efc476c68f1390f8a63add4d4"
BATCH_SIZE = 4
REMOVE_PUNCTUATION = str.maketrans("", "", punctuation)


class ProvenceCompressor:
    def __init__(self, device: str = "cpu", threshold: float = DEFAULT_PROVENCE_THRESHOLD) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from sentence_splitter import SentenceSplitter
        from transformers import DebertaV2Config, PreTrainedTokenizerFast

        from .provence_model import ProvencePruningModel

        checkpoint = snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, allow_patterns=["*.json", "model.safetensors"]
        )
        config_data, _ = DebertaV2Config.get_config_dict(checkpoint)
        config_data.pop("model_type")
        config = DebertaV2Config.from_dict(config_data)
        self._torch = torch
        self._device = torch.device(device)
        self._threshold = threshold
        self._max_tokens = config.max_position_embeddings
        self._tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint)
        self._splitter = SentenceSplitter(language="en")
        self._budget_encoding = tiktoken.get_encoding("cl100k_base")
        dtype = torch.bfloat16 if self._device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self._model, loading_info = ProvencePruningModel.from_pretrained(
            checkpoint, config=config, dtype=dtype, use_kernels=False, output_loading_info=True
        )
        if loading_info["missing_keys"] or loading_info["mismatched_keys"]:
            raise RuntimeError("Provence pruning checkpoint does not match the model")
        self._model.eval().to(self._device)
        self._inference_lock = Lock()

    def compress(self, state: str, ratio: float, *, questions: dict | None = None) -> str:
        if ratio == 1:
            return ""
        if ratio == 0 or not state.strip():
            return state

        count_tokens = self._budget_encoding.encode_ordinary
        original_tokens = len(count_tokens(state))
        removed_tokens = int(original_tokens * ratio)
        if not removed_tokens:
            return state

        instructions = dict.fromkeys(
            " ".join(instruction.lower().translate(REMOVE_PUNCTUATION).split())
            for question in (questions or {}).values()
            if isinstance(question, dict)
            and isinstance(instruction := question.get("instructions"), str)
        )
        queries = [
            self._tokenizer.encode(
                instruction, add_special_tokens=False, truncation=True, max_length=self._max_tokens // 2
            )
            for instruction in instructions if instruction
        ]
        if not queries:
            return state

        # [CLS] question [SEP] passage [SEP], with the same passage boundaries for every question.
        passage_budget = self._max_tokens - max(map(len, queries)) - 3
        passages = list(self._passages(state, passage_budget))
        candidates = []
        for start in range(0, len(passages), BATCH_SIZE):
            batch = passages[start : start + BATCH_SIZE]
            best = [[None] * len(passage) for passage in batch]
            for query in queries:
                probabilities = self._score(query, batch)
                for passage, scores, best_scores in zip(batch, probabilities, best, strict=True):
                    offset = 0
                    for index, (_, ids) in enumerate(passage):
                        end = offset + len(ids)
                        sentence_scores = scores[offset:end]
                        offset = end
                        # Provence rounds token predictions to a whole sentence by majority vote.
                        if sum(p > self._threshold for p in sentence_scores) * 2 > len(ids):
                            score = fmean(sentence_scores)
                            prior = best_scores[index]
                            best_scores[index] = score if prior is None else max(prior, score)
            candidates.extend(
                (text, score)
                for passage, scores in zip(batch, best, strict=True)
                for (text, _), score in zip(passage, scores, strict=True)
                if score is not None
            )
        return select_sentences(candidates, original_tokens - removed_tokens, count_tokens)

    def _passages(self, state: str, budget: int) -> Iterator[list[tuple[str, list[int]]]]:
        passage = []
        used = 0
        for line in state.splitlines():
            for sentence in self._splitter.split(line):
                encoded = self._tokenizer(
                    sentence, add_special_tokens=False, return_offsets_mapping=True, verbose=False
                )
                ids = encoded["input_ids"]
                offsets = encoded["offset_mapping"]
                for start in range(0, len(ids), budget):
                    end = start + budget
                    span_ids = ids[start:end]
                    if used + len(span_ids) > budget:
                        yield passage
                        passage = []
                        used = 0
                    start_char = offsets[start][0] if start else 0
                    end_char = offsets[end][0] if end < len(ids) else len(sentence)
                    passage.append((sentence[start_char:end_char], span_ids))
                    used += len(span_ids)
        if passage:
            yield passage

    def _score(self, query: list[int], passages: list[list[tuple[str, list[int]]]]) -> list[list[float]]:
        cls = self._tokenizer.cls_token_id
        sep = self._tokenizer.sep_token_id
        prefix = [cls, *query, sep]
        sequences = [
            prefix + [token for _, ids in passage for token in ids] + [sep]
            for passage in passages
        ]
        batch = self._tokenizer.pad({"input_ids": sequences}, padding=True, return_tensors="pt")
        with self._inference_lock, self._torch.inference_mode():
            logits = self._model(
                input_ids=batch["input_ids"].to(self._device),
                attention_mask=batch["attention_mask"].to(self._device),
            )
            return logits[:, len(prefix):].float().softmax(dim=-1)[..., 1].tolist()
