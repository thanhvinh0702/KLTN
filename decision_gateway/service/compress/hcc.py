"""Compress state with the trained HCC-Dual token-scoring hierarchy."""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

from ...models.settings import (
    DEFAULT_HCC_CHECKPOINT,
    DEFAULT_HIDCC_ANCHOR_CHECKPOINT,
    DEFAULT_HIDCC_CHECKPOINT,
    DEFAULT_HIDCC_SPEC_ANCHOR_CHECKPOINT,
)
from .base import CompressionInputError

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _text(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _serialize_question(question: dict) -> tuple[str, str]:
    """Map a named gateway question to the Q/O/R serialization used in training."""
    instructions = question.get("instructions")
    question_text = _text(instructions) if instructions is not None else ""
    criteria = question.get("criteria")
    question_type = question.get("type")
    parts = [question_text] if question_text else []

    if isinstance(criteria, dict):
        options = [(str(key), _text(value)) for key, value in criteria.items()]
    elif isinstance(criteria, list):
        options = [(str(index), _text(value)) for index, value in enumerate(criteria)]
    else:
        options = []
        if criteria is not None:
            parts.append(_text(criteria))

    # The MMDM adapter sends "name: shared criteria" for each synthetic choice.
    # Extract a shared rule exactly once, matching the notebook's canonical D.
    descriptions = [description.partition(": ") for _, description in options]
    shared = (
        question_type in ("choice", "multichoice")
        and len(options) > 1
        and all(name and separator and rule for name, separator, rule in descriptions)
        and len({rule for _, _, rule in descriptions}) == 1
    )
    if shared:
        parts.extend(f"{key}: {description[0]}" for (key, _), description in zip(options, descriptions, strict=True))
        parts.append(descriptions[0][2])
    else:
        parts.extend(f"{key}: {description}" for key, description in options)

    # Some request types carry additional decision constraints.
    extra = {key: value for key, value in question.items() if key not in {"instructions", "criteria", "type"}}
    if extra:
        parts.append(_text(extra))
    if not parts:
        return question_text, ""
    if question_type and question_type not in ("choice", "multichoice"):
        parts.append(f"Task: {_text(question_type)}")
    return question_text, "\n".join(parts)


def _chunks(ids: list[int], capacity: int) -> list[list[int]]:
    return [ids[start:start + capacity] for start in range(0, len(ids), capacity)]


def _render(state: str, offsets: list[tuple[int, int]], selected: list[int]) -> str:
    """Keep original character slices in source order, joining disjoint token runs."""
    if not selected:
        return ""
    intervals = []
    first = previous = selected[0]
    for index in selected[1:]:
        if index != previous + 1:
            intervals.append((offsets[first][0], offsets[previous][1]))
            first = index
        previous = index
    intervals.append((offsets[first][0], offsets[previous][1]))
    return " ".join(state[start:end] for start, end in intervals)


def _render_token_budget(state: str, encoding, tokenizer, ranked: list[int], budget: int) -> str:
    # Boundary fragments can cost more tokens when the rendered state is encoded again.
    offsets = encoding.offsets
    keep = budget
    while keep > 0:
        compressed = _render(state, offsets, sorted(ranked[:keep]))
        actual = len(tokenizer.encode(compressed, add_special_tokens=False).ids)
        if actual <= budget:
            return compressed
        keep -= max(1, actual - budget)
    return ""


class _CrossChunkCompressor:
    def __init__(self, device: str, checkpoint: str | Path, model_class: type) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer
        from transformers import AutoModelForTokenClassification

        checkpoint_path = Path(checkpoint).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        trained = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        missing = {"config", "model_state_dict", "encoder_model", "encoder_revision", "tokenizer_sha256"} - trained.keys()
        if missing:
            raise ValueError(f"Checkpoint {checkpoint_path} is missing: {', '.join(sorted(missing))}")
        config = SimpleNamespace(**trained["config"])
        try:
            model = self._build_model(model_class, config, trained)
            model.load_state_dict(trained["model_state_dict"], strict=True)
        except (AttributeError, KeyError, RuntimeError) as exc:
            raise ValueError(f"Checkpoint {checkpoint_path} is incompatible with {model_class.__name__}") from exc

        encoder_path = Path(snapshot_download(
            repo_id=trained["encoder_model"],
            revision=trained["encoder_revision"],
            local_files_only=True,
        ))
        tokenizer_path = encoder_path / "tokenizer.json"
        if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != trained["tokenizer_sha256"]:
            raise RuntimeError("HCC encoder tokenizer does not match the checkpoint")

        self._torch = torch
        self._device = torch.device(device)
        self._dtype = torch.float32
        if self._device.type == "cuda":
            with torch.cuda.device(self._device):
                self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self._config = config
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self._cls = self._tokenizer.token_to_id("[CLS]")
        self._sep = self._tokenizer.token_to_id("[SEP]")
        self._pad = self._tokenizer.token_to_id("[PAD]")
        if (
            None in (self._cls, self._sep, self._pad)
            or self._tokenizer.num_special_tokens_to_add(False) != 2
            or self._tokenizer.num_special_tokens_to_add(True) != 3
        ):
            raise RuntimeError("HCC requires the BERT single/pair input format")

        pretrained = AutoModelForTokenClassification.from_pretrained(
            encoder_path, local_files_only=True, dtype=self._dtype
        )
        self._encoder = pretrained.base_model
        if "encoder_state_dict" in trained:
            self._encoder.load_state_dict(trained["encoder_state_dict"], strict=True)
        elif trained.get("backbone_frozen") is False:
            raise RuntimeError("HCC full fine-tuning checkpoint is missing encoder_state_dict")
        if (
            self._encoder.config.hidden_size != config.hidden_size
            or self._encoder.config.max_position_embeddings < config.window
            or self._encoder.config.type_vocab_size < 2
            or not 0 <= config.question_cap < config.window - 3
        ):
            raise RuntimeError("HCC local encoder does not match the checkpoint configuration")
        self._encoder.requires_grad_(False).eval().to(self._device)

        self._model = model.requires_grad_(False).eval().to(self._device)
        self._inference_lock = Lock()

    def _build_model(self, model_class: type, config: SimpleNamespace, trained: dict):
        return model_class(config)

    def _model_inputs(self, state, state_offsets, state_chunks, query, specification, spec_offsets, spec_chunks) -> tuple:
        """Extra hierarchy inputs derived from the source texts."""
        return ()

    def compress(self, state: str, ratio: float, *, questions: dict | None = None) -> str:
        if ratio == 1:
            return ""
        if ratio == 0 or not state.strip():
            return state
        if not 0 <= ratio <= 1:
            raise CompressionInputError("HCC compression ratio must be between 0 and 1")

        specifications = []
        for question in (questions or {}).values():
            if isinstance(question, dict):
                query, specification = _serialize_question(question)
                if specification.strip():
                    specifications.append((query, specification))
        if not specifications:
            return state

        encoded = self._tokenizer.encode(state, add_special_tokens=False)
        state_ids = encoded.ids
        budget = len(state_ids) - int(len(state_ids) * ratio)
        if budget == len(state_ids):
            return state

        torch = self._torch
        # All questions refer to the same original state positions. Taking the
        # maximum relevance preserves evidence required by any named question.
        with self._inference_lock, torch.inference_mode():
            scores = None
            for query, specification in specifications:
                current = self._score(state, encoded, query, specification)
                scores = current if scores is None else torch.maximum(scores, current)
            ranked = torch.argsort(scores, descending=True, stable=True).tolist()

        return _render_token_budget(state, encoded, self._tokenizer, ranked, budget)

    def _score(self, state: str, encoded, query: str, specification: str):
        torch = self._torch
        state_ids = encoded.ids
        config = self._config
        query_ids = self._tokenizer.encode(query, add_special_tokens=False).ids[:config.question_cap]
        encoded_spec = self._tokenizer.encode(specification, add_special_tokens=False)
        specification_chunks = _chunks(encoded_spec.ids, config.window - 2)
        state_chunks = _chunks(state_ids, config.window - len(query_ids) - 3)
        if max(len(specification_chunks), len(state_chunks)) > config.max_chunks_per_stream:
            raise CompressionInputError(
                f"HCC supports at most {config.max_chunks_per_stream} chunks per specification or state stream"
            )
        if not specification_chunks:
            return torch.ones(len(state_ids), device=self._device)
        h_d, valid_d = self._encode_chunks(specification_chunks)
        h_s, valid_s = self._encode_chunks(state_chunks, query_ids)

        # Match the notebook's mixed-precision hierarchy and original state ordering.
        autocast = (
            torch.autocast(device_type="cuda", dtype=self._dtype)
            if self._dtype != torch.float32 else nullcontext()
        )
        with autocast:
            logits = self._model(h_d, valid_d, h_s, valid_s, *self._model_inputs(
                state, encoded.offsets, state_chunks,
                query, specification, encoded_spec.offsets, specification_chunks,
            ))
        if logits.shape != (len(state_ids), 2):
            raise RuntimeError("HCC token scores do not align with the original state")
        return logits.float().softmax(dim=-1)[:, 1]

    def _encode_chunks(self, chunks: list[list[int]], query: list[int] | None = None):
        torch = self._torch
        if query is None:
            prefix = [self._cls]
        else:
            prefix = [self._cls, *query, self._sep]
        content_start = len(prefix)
        features = []
        batch_size = self._config.local_batch_size

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            sequences = [prefix + chunk + [self._sep] for chunk in batch]
            width = max(map(len, sequences))
            input_ids = torch.full((len(batch), width), self._pad, dtype=torch.long)
            attention_mask = torch.zeros_like(input_ids)
            token_types = torch.zeros_like(input_ids)
            for index, sequence in enumerate(sequences):
                input_ids[index, :len(sequence)] = torch.tensor(sequence)
                attention_mask[index, :len(sequence)] = 1
                if query is not None:
                    token_types[index, content_start:len(sequence)] = 1
            hidden = self._encoder(
                input_ids=input_ids.to(self._device),
                attention_mask=attention_mask.to(self._device),
                token_type_ids=token_types.to(self._device),
            ).last_hidden_state
            for index, chunk in enumerate(batch):
                content = hidden[index, content_start:content_start + len(chunk)]
                # The frozen notebook cache stored content representations in fp16.
                features.append(content.to(dtype=torch.float16).clone())

        padded = torch.nn.utils.rnn.pad_sequence(features, batch_first=True).float()
        lengths = torch.tensor([len(chunk) for chunk in chunks], device=self._device)
        valid = torch.arange(padded.shape[1], device=self._device)[None, :] < lengths[:, None]
        return padded, valid


class HCCCompressor(_CrossChunkCompressor):
    def __init__(self, device: str = "cpu", checkpoint: str | Path = DEFAULT_HCC_CHECKPOINT) -> None:
        from .hcc_model import HCCDual

        super().__init__(device, checkpoint, HCCDual)


class HiDCCCompressor(_CrossChunkCompressor):
    def __init__(self, device: str = "cpu", checkpoint: str | Path = DEFAULT_HIDCC_CHECKPOINT) -> None:
        from .hidcc_v2_model import HiDCCV2

        super().__init__(device, checkpoint, HiDCCV2)


class HiDCCAnchorCompressor(_CrossChunkCompressor):
    """HiDCC v2 that also shares verbatim sentences between chunks."""

    def __init__(self, device: str = "cpu", checkpoint: str | Path = DEFAULT_HIDCC_ANCHOR_CHECKPOINT) -> None:
        from .hidcc_anchor_model import HiDCCAnchor

        super().__init__(device, checkpoint, HiDCCAnchor)

    def _build_model(self, model_class: type, config: SimpleNamespace, trained: dict):
        # Pre- and post-norm weights have identical shapes, so the choice must be explicit.
        return model_class(config, norm=trained["norm"], anchor_budget=trained["anchor_budget"])

    def _model_inputs(self, state, state_offsets, state_chunks, query, specification, spec_offsets, spec_chunks) -> tuple:
        from .hidcc_anchor_model import split_segments

        return (split_segments(state, state_offsets, list(map(len, state_chunks)), self._model.anchor_budget),)


class HiDCCSpecAnchorCompressor(_CrossChunkCompressor):
    """Anchor variant that reads specification slots and chosen rule sentences."""

    def __init__(self, device: str = "cpu", checkpoint: str | Path = DEFAULT_HIDCC_SPEC_ANCHOR_CHECKPOINT) -> None:
        from .hidcc_anchor_model import HiDCCSpecAnchor

        super().__init__(device, checkpoint, HiDCCSpecAnchor)

    def _build_model(self, model_class: type, config: SimpleNamespace, trained: dict):
        return model_class(
            config, norm=trained["norm"], anchor_budget=trained["anchor_budget"],
            spec_anchor_budget=trained["spec_anchor_budget"],
        )

    def _model_inputs(self, state, state_offsets, state_chunks, query, specification, spec_offsets, spec_chunks) -> tuple:
        from .hidcc_anchor_model import SpecSegments, split_segments

        limit = self._model.anchor_budget
        # The serialized specification starts with the question text.
        question_tokens = sum(start < len(query) for start, _ in spec_offsets)
        return (
            split_segments(state, state_offsets, list(map(len, state_chunks)), limit),
            SpecSegments(
                split_segments(specification, spec_offsets, list(map(len, spec_chunks)), limit), question_tokens
            ),
        )
