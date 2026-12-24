"""Compress state with the published CPC-1.0 Llama 1B encoder."""

from collections.abc import Iterator
from threading import Lock

import tiktoken

from .sentence_budget import select_sentences

BASE_MODEL = "unsloth/Llama-3.2-1B-Instruct"
BASE_REVISION = "5a8abab4a5d6f164389b1079fb721cfab8d7126c"
ADAPTER = "deadcode99/cpc-1.0-llama-1b-ds-v5-iter66-lora-bidirectional-attn"
ADAPTER_REVISION = "44efd946186536e444dd1ac1e953f743e549d191"
TOKENIZER = "deadcode99/cpc-1.0-llama-1b-tokenizer"
TOKENIZER_REVISION = "8e07999ee9807970627c45904bbcca1926d04a0c"
MAX_WINDOW_TOKENS = 6144


class CPCCompressor:
    def __init__(self, device: str = "cpu") -> None:
        import torch
        from peft import PeftModel
        from sentence_splitter import SentenceSplitter
        from transformers import LlamaModel, PreTrainedTokenizerFast

        self._torch = torch
        self._device = torch.device(device)
        self._tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
        self._splitter = SentenceSplitter(language="en")
        self._budget_encoding = tiktoken.get_encoding("cl100k_base")
        dtype = torch.float32 if self._device.type == "cpu" else torch.bfloat16
        encoder = LlamaModel.from_pretrained(
            BASE_MODEL,
            revision=BASE_REVISION,
            dtype=dtype,
            attn_implementation="sdpa",
            use_kernels=False,
            device_map={"": device},
        )
        encoder.config.is_causal = False
        if len(self._tokenizer) > encoder.get_input_embeddings().num_embeddings:
            encoder.resize_token_embeddings(len(self._tokenizer), mean_resizing=False)
        self._encoder = PeftModel.from_pretrained(
            encoder, ADAPTER, revision=ADAPTER_REVISION, autocast_adapter_dtype=False
        ).merge_and_unload().eval()
        # Keep long forward passes from different gateway requests from sharing activation memory.
        self._inference_lock = Lock()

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
        if not removed_tokens:
            return state

        candidates: list[tuple[str, float]] = []
        torch = self._torch
        normalize = torch.nn.functional.normalize
        with self._inference_lock, torch.inference_mode():
            query_embeddings = normalize(torch.stack([
                self._encode(self._tokenizer.encode(
                    instruction, add_special_tokens=False, truncation=True, max_length=MAX_WINDOW_TOKENS
                )).mean(dim=0, dtype=torch.float32)
                for instruction in instructions
            ]))
            for window in self._windows(state):
                token_ids = []
                spans = []
                for _, ids in window:
                    start = len(token_ids)
                    token_ids.extend(ids)
                    spans.append(slice(start, len(token_ids)))
                hidden = self._encode(token_ids)
                sentence_embeddings = normalize(torch.stack([
                    hidden[span].mean(dim=0, dtype=torch.float32) for span in spans
                ]))
                scores = (sentence_embeddings @ query_embeddings.T).amax(dim=1).tolist()
                candidates.extend((text, score) for (text, _), score in zip(window, scores, strict=True))
                del hidden

        return select_sentences(candidates, original_tokens - removed_tokens, count_tokens)

    def _encode(self, token_ids: list[int]):
        input_ids = self._torch.tensor([token_ids], dtype=self._torch.long, device=self._device)
        return self._encoder(input_ids=input_ids, use_cache=False, is_causal=False).last_hidden_state[0]

    def _windows(self, state: str) -> Iterator[list[tuple[str, list[int]]]]:
        window = []
        used = 0
        for line in state.splitlines():
            for sentence in self._splitter.split(line):
                for text, ids in self._sentence_spans(sentence):
                    if used + len(ids) > MAX_WINDOW_TOKENS:
                        yield window
                        window = []
                        used = 0
                    window.append((text, ids))
                    used += len(ids)
        if window:
            yield window

    def _sentence_spans(self, sentence: str) -> Iterator[tuple[str, list[int]]]:
        encoded = self._tokenizer(
            sentence, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        ids = encoded["input_ids"]
        if not ids:
            return
        if len(ids) <= MAX_WINDOW_TOKENS:
            yield sentence, ids
            return

        # Retain the exact source text when a sentence itself needs several spans.
        offsets = encoded["offset_mapping"]
        step = MAX_WINDOW_TOKENS // 20
        for start in range(0, len(ids), step):
            end = start + step
            start_char = offsets[start][0] if start else 0
            end_char = offsets[end][0] if end < len(ids) else len(sentence)
            yield sentence[start_char:end_char], ids[start:end]
