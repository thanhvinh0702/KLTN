"""Select sentences using Sentinel's public last-token attention probe."""

import json
import re
from collections.abc import Iterator
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from typing import Any

import tiktoken

from ...models.settings import DEFAULT_SENTINEL_PROBE, DEFAULT_SENTINEL_WINDOW_TOKENS
from .sentence_budget import select_sentences

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROBE_ATTENTION = "decision_gateway_sentinel_sdpa"
# Sentence ends, optionally followed by a closing quote or bracket, and line breaks: records and
# logs often have no sentence punctuation.
SENTENCE_BOUNDARY = re.compile(r"""(?<=[.!?])\s+|(?<=[.!?]["'”’)\]])\s+|(?<=[。！？])|\n+""")
# Longer unpunctuated runs, such as minified JSON, are cut so that part of them can fit the budget.
MAX_SENTENCE_TOKENS = 128
PROJECT_ROOT = Path(__file__).resolve().parents[3]
_active_probe: ContextVar[tuple[int, int, list[Any]] | None] = ContextVar("sentinel_probe", default=None)


def _probe_attention(module, query, key, value, attention_mask, scaling, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    capture = _active_probe.get()
    if capture is not None:
        start, end, rows = capture
        context_keys = key[..., start:end, :].repeat_interleave(module.num_key_value_groups, dim=1)
        scores = (query[..., -1:, :] @ context_keys.transpose(-1, -2)).float() * scaling
        # A softmax over context alone is equivalent to renormalizing the final row within context.
        rows.append(scores[0, :, 0].softmax(dim=-1))
    return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)


def _load_probe(path: str | Path) -> tuple[list[float], float]:
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Sentinel probe not found: {path}")
    probe = json.loads(path.read_text(encoding="utf-8"))
    if missing := {"coefficients", "intercept"} - probe.keys():
        raise ValueError(f"Sentinel probe {path} is missing: {', '.join(sorted(missing))}")
    if probe.get("base_model", MODEL_ID) != MODEL_ID:
        raise ValueError(f"Sentinel probe {path} was trained for {probe['base_model']}, not {MODEL_ID}")
    return probe["coefficients"], probe["intercept"]


class SentinelCompressor:
    def __init__(
        self,
        device: str = "cpu",
        window_tokens: int = DEFAULT_SENTINEL_WINDOW_TOKENS,
        probe: str | Path = DEFAULT_SENTINEL_PROBE,
    ) -> None:
        import torch
        from transformers import AttentionInterface, AttentionMaskInterface, AutoModel, AutoTokenizer
        from transformers.masking_utils import sdpa_mask

        coefficients, self._bias = _load_probe(probe)
        AttentionInterface.register(PROBE_ATTENTION, _probe_attention)
        AttentionMaskInterface.register(PROBE_ATTENTION, sdpa_mask)
        self._torch = torch
        self._device = torch.device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_fast=True)
        dtype = torch.float16 if self._device.type == "cuda" else torch.float32
        self._model = AutoModel.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=True, dtype=dtype,
            attn_implementation=PROBE_ATTENTION,
        ).eval().to(self._device)
        self._window_tokens = min(window_tokens, self._model.config.max_position_embeddings)
        width = self._model.config.num_hidden_layers * self._model.config.num_attention_heads
        if len(coefficients) != width:
            raise ValueError("Sentinel probe does not match the proxy's attention heads")
        self._weights = torch.tensor(coefficients, dtype=torch.float32, device=self._device)
        self._encoding = tiktoken.get_encoding("cl100k_base")
        self._prefix = self._encode("Given the following information:")
        self._question_prefix = self._encode(
            "\nAnswer the following question based on the given information with one or few words:"
        )
        self._answer_prefix = self._encode("\nAnswer:")
        self._forward_lock = Lock()

    def _encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False, verbose=False)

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

        count_tokens = self._encoding.encode_ordinary
        original_tokens = len(count_tokens(state))
        removed_tokens = int(original_tokens * ratio)
        if not removed_tokens:
            return state
        budget = original_tokens - removed_tokens
        query_limit = min(256, self._window_tokens // 4)
        suffixes = [
            [*self._question_prefix, *self._encode(" " + instruction)[:query_limit], *self._answer_prefix]
            for instruction in instructions
        ]
        context_limit = self._window_tokens - len(self._prefix) - max(map(len, suffixes))

        candidates = []
        for window in self._windows(state, context_limit):
            context = []
            spans = []
            for _, tokens in window:
                start = len(context)
                context.extend(tokens)
                spans.append((start, len(context)))
            scores = [self._score(context, spans, suffix) for suffix in suffixes]
            for (text, _), values in zip(window, zip(*scores, strict=True), strict=True):
                candidates.append((text, max(values)))

        return select_sentences(candidates, budget, count_tokens)

    def _windows(self, state: str, limit: int) -> Iterator[list[tuple[str, list[int]]]]:
        window = []
        used = 0
        for sentence in SENTENCE_BOUNDARY.split(state):
            sentence = sentence.strip()
            if not sentence:
                continue
            text = " " + sentence
            encoded = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
            ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"]
            for start, end in self._pieces(text, offsets, min(limit, MAX_SENTENCE_TOKENS)):
                tokens = ids[start:end]
                if used + len(tokens) > limit:
                    yield window
                    window = []
                    used = 0
                window.append((text[offsets[start][0]:offsets[end - 1][1]].strip(), tokens))
                used += len(tokens)
        if window:
            yield window

    @staticmethod
    def _pieces(text: str, offsets: list[tuple[int, int]], limit: int) -> Iterator[tuple[int, int]]:
        """Token ranges of at most `limit`, cut before a space or after a separator when possible."""
        start = 0
        while len(offsets) - start > limit:
            end = next(
                (cut for cut in range(start + limit, start + limit // 2, -1)
                 if text[offsets[cut][0]].isspace() or text[offsets[cut][0] - 1] in ",;|}]\t "),
                start + limit,
            )
            yield start, end
            start = end
        yield start, len(offsets)

    def _score(self, context: list[int], spans: list[tuple[int, int]], suffix: list[int]) -> list[float]:
        torch = self._torch
        rows: list[Any] = []
        start = len(self._prefix)
        input_ids = torch.tensor([[*self._prefix, *context, *suffix]], device=self._device)
        with self._forward_lock, torch.inference_mode():
            token = _active_probe.set((start, start + len(context), rows))
            try:
                self._model(input_ids=input_ids, use_cache=False)
            finally:
                _active_probe.reset(token)
            attention = torch.cat(rows)
            sums = torch.cat((attention.new_zeros((attention.shape[0], 1)), attention.cumsum(dim=-1)), dim=-1)
            span_starts, span_ends = torch.tensor(spans, device=self._device).T
            features = (sums[:, span_ends] - sums[:, span_starts]).T
            return (features @ self._weights + self._bias).sigmoid().tolist()
