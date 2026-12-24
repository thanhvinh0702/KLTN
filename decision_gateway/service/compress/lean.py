"""Run the public LEAN-base checkpoint for question-aware state compression."""

import re
from collections.abc import Iterator
from pathlib import Path

import tiktoken

from .sentence_budget import select_sentences

MODEL_ID = "nlpai-lab/LEAN-base"
MAX_SEQUENCE_TOKENS = 512
MAX_QUESTION_TOKENS = 128
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+|\n+")


class LeanCompressor:
    def __init__(self, device: str = "cpu") -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoTokenizer

        checkpoint = Path(
            snapshot_download(
                MODEL_ID,
                allow_patterns=["*.json", "*.safetensors", "classifier.pt", "pooling_head.pt"],
            )
        )
        self._torch = torch
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
        self._encoder = AutoModel.from_pretrained(checkpoint).eval().to(device)
        self._budget_encoding = tiktoken.get_encoding("cl100k_base")

        # LEAN publishes the ModernBERT encoder and its two inference heads separately.
        classifier = torch.load(checkpoint / "classifier.pt", map_location=device, weights_only=True)
        pooling = torch.load(checkpoint / "pooling_head.pt", map_location=device, weights_only=True)
        self._classifier_weight = classifier["weight"].float()
        self._classifier_bias = classifier["bias"].float()
        self._attention_query = pooling["attn_query"].float()
        self._projection = pooling["out_proj.weight"].float()

    def compress(self, state: str, ratio: float, *, questions: dict | None = None) -> str:
        if ratio == 1:
            return ""
        if ratio == 0 or not state.strip():
            return state

        instructions = dict.fromkeys(
            instruction.strip()
            for question in (questions or {}).values()
            if isinstance(question, dict)
            and isinstance(instruction := question.get("instructions"), str)
            and instruction.strip()
        )
        if not instructions:
            return state

        count_tokens = self._budget_encoding.encode_ordinary
        original_tokens = len(count_tokens(state))
        removed_tokens = int(original_tokens * ratio)
        if removed_tokens == 0:
            return state
        budget = original_tokens - removed_tokens

        queries = [
            self._tokenizer.encode(text, add_special_tokens=False, verbose=False)[:MAX_QUESTION_TOKENS]
            for text in instructions
        ]

        # Each passage accounts for its sentence separators separately.
        max_passage_tokens = MAX_SEQUENCE_TOKENS - max(map(len, queries)) - 2
        candidates: list[tuple[str, float]] = []
        with self._torch.inference_mode():
            for passage in self._passages(state, max_passage_tokens):
                scores = [self._score_passage(query, passage) for query in queries]
                # A shared state can contain evidence needed by any named question.
                for (text, _), values in zip(passage, zip(*scores, strict=True), strict=True):
                    candidates.append((text, max(values)))

        return select_sentences(candidates, budget, count_tokens)

    def _passages(self, state: str, budget: int) -> Iterator[list[tuple[str, list[int]]]]:
        passage = []
        used = 0
        for sentence in SENTENCE_BOUNDARY.split(state):
            sentence = sentence.strip()
            if not sentence:
                continue
            encoded = self._tokenizer(
                sentence, add_special_tokens=False, return_offsets_mapping=True, verbose=False
            )
            ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"]
            # Split a single long sentence or code line without dropping its tail.
            for start in range(0, len(ids), budget - 1):
                end = min(start + budget - 1, len(ids))
                text = sentence[offsets[start][0]:offsets[end - 1][1]]
                cost = end - start + 1
                if used + cost > budget:
                    yield passage
                    passage = []
                    used = 0
                passage.append((text, ids[start:end]))
                used += cost
        if passage:
            yield passage

    def _score_passage(self, query: list[int], passage: list[tuple[str, list[int]]]) -> list[float]:
        torch = self._torch
        separator = self._tokenizer.sep_token_id
        ids = [self._tokenizer.cls_token_id, *query, separator]
        spans = []
        for _, sentence_ids in passage:
            spans.append(slice(len(ids), len(ids) + len(sentence_ids)))
            ids.extend((*sentence_ids, separator))

        input_ids = torch.tensor([ids], device=self._device)
        hidden = self._encoder(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids)
        ).last_hidden_state[0]
        states = hidden.float().reshape(len(ids), *self._attention_query.shape)
        scale = self._attention_query.shape[-1] ** -0.5
        attention = (states * self._attention_query).sum(-1) * scale
        pooled = torch.stack([
            (attention[span].softmax(dim=0).unsqueeze(-1) * states[span]).sum(dim=0).flatten()
            for span in spans
        ])
        features = torch.nn.functional.linear(pooled, self._projection)
        logits = torch.nn.functional.linear(features, self._classifier_weight, self._classifier_bias)
        return logits.softmax(dim=-1)[:, 1].tolist()
