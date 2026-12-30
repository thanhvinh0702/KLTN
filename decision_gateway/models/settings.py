"""Resolved gateway settings and defaults shared with the configuration loader."""

from dataclasses import dataclass, field

DEFAULT_DATABASE_URL = "postgresql://decision_gateway:decision_gateway@127.0.0.1:5432/decision_gateway"
DEFAULT_ADMIN_PASSWORD = "123123123"
DEFAULT_SENTINEL_WINDOW_TOKENS = 32768
DEFAULT_SENTINEL_PROBE = "decision_gateway/service/compress/sentinel_probe.json"
DEFAULT_PROVENCE_THRESHOLD = 0.1
DEFAULT_HCC_CHECKPOINT = "models/hcc-dual/synthetic-hcc-3epochs/best.pt"
DEFAULT_HIDCC_CHECKPOINT = "models/hidcc-v2/synthetic-hcc-full-finetune-3epochs/best.pt"
DEFAULT_HIDCC_ANCHOR_CHECKPOINT = "models/hidcc-v2-anchor/synthetic-hcc-joint-postnorm-7epochs/best.pt"
DEFAULT_HIDCC_SPEC_ANCHOR_CHECKPOINT = "models/hidcc-v2-anchor/synthetic-hcc-spec-anchor-prenorm-7epochs/best.pt"
DEFAULT_LLMLINGUA_CHECKPOINT = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
DEFAULT_LLMLINGUA_PREFIX_CHECKPOINT = "models/llmlingua2-spec-prefix/babilong-500-full-finetune-3epochs/best_model"


@dataclass(frozen=True)
class Settings:
    timeout: float
    compression_strategy: str = "random"
    llmlingua_device: str = "cpu"
    llmlingua_batch_size: int = 50
    lean_device: str = "cpu"
    database_url: str = field(default=DEFAULT_DATABASE_URL, repr=False)
    admin_password: str = field(default=DEFAULT_ADMIN_PASSWORD, repr=False)
    sentinel_device: str = "cpu"
    sentinel_window_tokens: int = DEFAULT_SENTINEL_WINDOW_TOKENS
    cpc_device: str = "cpu"
    provence_device: str = "cpu"
    provence_threshold: float = DEFAULT_PROVENCE_THRESHOLD
    hcc_device: str = "cpu"
    hcc_checkpoint: str = DEFAULT_HCC_CHECKPOINT
    llmlingua_checkpoint: str = DEFAULT_LLMLINGUA_CHECKPOINT
    hidcc_device: str = "cpu"
    hidcc_checkpoint: str = DEFAULT_HIDCC_CHECKPOINT
    hidcc_anchor_device: str = "cpu"
    hidcc_anchor_checkpoint: str = DEFAULT_HIDCC_ANCHOR_CHECKPOINT
    hidcc_spec_anchor_device: str = "cpu"
    hidcc_spec_anchor_checkpoint: str = DEFAULT_HIDCC_SPEC_ANCHOR_CHECKPOINT
    llmlingua_prefix_checkpoint: str = DEFAULT_LLMLINGUA_PREFIX_CHECKPOINT
    sentinel_probe: str = DEFAULT_SENTINEL_PROBE
