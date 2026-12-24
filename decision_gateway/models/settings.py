"""Resolved gateway settings and defaults shared with the configuration loader."""

from dataclasses import dataclass, field

DEFAULT_DATABASE_URL = "postgresql://decision_gateway:decision_gateway@127.0.0.1:5432/decision_gateway"
DEFAULT_ADMIN_PASSWORD = "123123123"
DEFAULT_SENTINEL_WINDOW_TOKENS = 32768
DEFAULT_PROVENCE_THRESHOLD = 0.1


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
