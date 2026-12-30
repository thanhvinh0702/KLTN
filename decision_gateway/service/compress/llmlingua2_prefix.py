"""Compress state with the specification-conditioned LLMLingua-2 export."""

import json
from contextlib import nullcontext
from pathlib import Path
from threading import Lock

from .base import CompressionInputError
from .hcc import _chunks, _render_token_budget, _serialize_question

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve_export(checkpoint: str | Path) -> Path:
    path = Path(checkpoint).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if (path / "config.json").is_file():
        return path
    export = path / "best_model"
    if (export / "config.json").is_file():
        return export
    raise FileNotFoundError(f"LLMLingua-2 prefix model export not found in {path}; use the best_model directory")


class LLMLingua2PrefixCompressor:
    def __init__(self, device: str, batch_size: int, checkpoint: str | Path) -> None:
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModelForTokenClassification

        path = _resolve_export(checkpoint)
        config_data = json.loads((path / "config.json").read_text(encoding="utf-8"))
        conditioning = config_data.get("llmlingua2_conditioning", {})
        if not isinstance(conditioning, dict) or conditioning.get("architecture") != "llmlingua2_spec_prefix":
            raise ValueError(f"Unsupported LLMLingua-2 conditioning metadata in {path}")
        self._torch = torch
        self._device = torch.device(device)
        self._batch_size = batch_size
        self._specification_cap = conditioning.get("specification_cap")
        self._tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self._cls, self._sep, self._pad = (
            self._tokenizer.token_to_id(token) for token in ("[CLS]", "[SEP]", "[PAD]")
        )
        model = AutoModelForTokenClassification.from_pretrained(path, local_files_only=True, dtype=torch.float32)
        config = model.config
        self._window = config.max_position_embeddings
        if (
            config.model_type != "bert"
            or config.num_labels != 2
            or config.type_vocab_size < 2
            or None in (self._cls, self._sep, self._pad)
            or not isinstance(self._specification_cap, int)
            or not 0 < self._specification_cap <= self._window - 4
            or self._batch_size < 1
        ):
            raise ValueError(f"Invalid specification-conditioned LLMLingua-2 configuration in {path}")
        self._model = model.requires_grad_(False).eval().to(self._device)
        self._amp_dtype = None
        if self._device.type == "cuda":
            with torch.cuda.device(self._device):
                self._amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self._inference_lock = Lock()

    def _score(self, state_ids: list[int], specification: str):
        torch = self._torch
        spec_ids = self._tokenizer.encode(specification, add_special_tokens=False).ids[:self._specification_cap]
        prefix = [self._cls, *spec_ids, self._sep]
        content_start = len(prefix)
        chunks = _chunks(state_ids, self._window - content_start - 1)
        scores = []
        for start in range(0, len(chunks), self._batch_size):
            batch = chunks[start:start + self._batch_size]
            sequences = [prefix + chunk + [self._sep] for chunk in batch]
            width = max(map(len, sequences))
            input_ids = torch.full((len(batch), width), self._pad, dtype=torch.long)
            attention = torch.zeros_like(input_ids)
            token_types = torch.zeros_like(input_ids)
            for i, sequence in enumerate(sequences):
                input_ids[i, :len(sequence)] = torch.tensor(sequence)
                attention[i, :len(sequence)] = 1
                token_types[i, content_start:len(sequence)] = 1
            autocast = torch.autocast("cuda", dtype=self._amp_dtype) if self._amp_dtype else nullcontext()
            with autocast:
                logits = self._model(
                    input_ids=input_ids.to(self._device),
                    attention_mask=attention.to(self._device),
                    token_type_ids=token_types.to(self._device),
                ).logits
            for i, chunk in enumerate(batch):
                content_logits = logits[i, content_start:content_start + len(chunk)]
                scores.append(content_logits.float().softmax(dim=-1)[:, 1])
        return torch.cat(scores)

    def compress(self, state: str, ratio: float, *, questions: dict | None = None) -> str:
        if ratio == 1:
            return ""
        if ratio == 0 or not state.strip():
            return state
        if not 0 <= ratio <= 1:
            raise CompressionInputError("LLMLingua-2 prefix compression ratio must be between 0 and 1")

        specifications = []
        for question in (questions or {}).values():
            if isinstance(question, dict):
                _, specification = _serialize_question(question)
                if specification.strip():
                    specifications.append(specification)
        if not specifications:
            return state

        encoded = self._tokenizer.encode(state, add_special_tokens=False)
        budget = len(encoded.ids) - int(len(encoded.ids) * ratio)
        if budget == len(encoded.ids):
            return state
        torch = self._torch
        with self._inference_lock, torch.inference_mode():
            scores = self._score(encoded.ids, specifications[0])
            for specification in specifications[1:]:
                scores = torch.maximum(scores, self._score(encoded.ids, specification))
            ranked = torch.argsort(scores, descending=True, stable=True).tolist()
        return _render_token_budget(state, encoded, self._tokenizer, ranked, budget)
