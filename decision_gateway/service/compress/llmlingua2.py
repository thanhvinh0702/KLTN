"""Compress text state with a configurable LLMLingua-2 token classifier."""

import hashlib
from pathlib import Path

from ...models.settings import DEFAULT_LLMLINGUA_CHECKPOINT

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve_checkpoint(checkpoint: str | Path) -> str | Path:
    """Resolve local paths relative to the repository; retain Hugging Face IDs."""
    value = str(checkpoint)
    path = Path(value).expanduser()
    local_path = path if path.is_absolute() else PROJECT_ROOT / path
    if local_path.exists():
        return local_path
    if (
        path.is_absolute()
        or value.startswith(("./", "../", "~"))
        or path.suffix in {".pt", ".pth"}
        or len(path.parts) > 2
        or path.parts[0] in {"models", "runs"}
    ):
        raise FileNotFoundError(f"LLMLingua-2 checkpoint not found: {local_path}")
    return value


def _load_notebook_checkpoint(path: Path, device: str, batch_size: int):
    import torch
    from huggingface_hub import snapshot_download
    from llmlingua import PromptCompressor

    trained = torch.load(path, map_location="cpu", weights_only=True)
    if trained.get("architecture") != "llmlingua2_state_only":
        raise ValueError("Expected an LLMLingua-2 baseline checkpoint from the training notebook")
    encoder_path = Path(snapshot_download(
        repo_id=trained["encoder_model"],
        revision=trained["encoder_revision"],
        local_files_only=True,
    ))
    tokenizer_path = encoder_path / "tokenizer.json"
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != trained["tokenizer_sha256"]:
        raise RuntimeError("LLMLingua-2 tokenizer does not match the checkpoint")

    class CheckpointCompressor(PromptCompressor):
        def __init__(self, weights, **kwargs):
            self._checkpoint_weights = weights
            super().__init__(**kwargs)

        def load_model(self, model_name, device_map, model_config):
            super().load_model(model_name, device_map, model_config)
            # Load the exact trained vocabulary and classifier before the
            # library adds its extra force-preservation tokens.
            self.model.load_state_dict(self._checkpoint_weights, strict=True)
            del self._checkpoint_weights

    return CheckpointCompressor(
        weights=trained["model_state_dict"],
        model_name=str(encoder_path),
        use_llmlingua2=True,
        device_map=device,
        model_config={"local_files_only": True},
        llmlingua2_config={"max_batch_size": batch_size},
    )


class LLMLingua2Compressor:
    def __init__(
        self,
        device: str = "cpu",
        batch_size: int = 50,
        checkpoint: str | Path = DEFAULT_LLMLINGUA_CHECKPOINT,
    ) -> None:
        from llmlingua import PromptCompressor

        source = _resolve_checkpoint(checkpoint)
        if isinstance(source, Path) and source.is_file():
            self._compressor = _load_notebook_checkpoint(source, device, batch_size)
        else:
            self._compressor = PromptCompressor(
                model_name=str(source),
                use_llmlingua2=True,
                device_map=device,
                model_config={"local_files_only": True} if isinstance(source, Path) else {},
                llmlingua2_config={"max_batch_size": batch_size},
            )

        config = self._compressor.model.config
        if config.num_labels != 2:
            raise RuntimeError("LLMLingua-2 requires a binary KEEP/DROP token classifier")
        # LLMLingua's wordpiece helpers inspect model_name for the tokenizer
        # family. A directory such as best_model contains no such identifier.
        if config.model_type == "bert":
            self._compressor.model_name = DEFAULT_LLMLINGUA_CHECKPOINT
        elif config.model_type == "xlm-roberta":
            self._compressor.model_name = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
        else:
            raise RuntimeError(f"Unsupported LLMLingua-2 model type: {config.model_type}")
        self._compressor.model.eval()

    def compress(self, state: str, ratio: float, *, questions: dict | None = None) -> str:
        if ratio == 1:
            return ""
        if ratio == 0 or not state.strip():
            return state

        # The gateway specifies the fraction to remove. LLMLingua expects the fraction to keep.
        result = self._compressor.compress_prompt(state, rate=1 - ratio)
        return result["compressed_prompt"]
