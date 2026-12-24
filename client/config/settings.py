"""Load client settings from arguments, environment, and the local .env file."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1/systemone"
DEFAULT_TIMEOUT = 300
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
BENCHMARK_CONCURRENCY_ENV = "DECISION_BENCHMARK_CONCURRENCY"


@dataclass(frozen=True)
class ClientConfig:
    base_url: str
    api_key: str | None = field(repr=False)
    model: str | None
    compress: bool
    compression_ratio: float | None
    compression_strategy: str | None = None


def load_config(base_url: str | None, api_key: str | None) -> ClientConfig:
    file_config = dotenv_values(ENV_FILE)
    if not base_url:
        base_url = os.getenv("DECISION_BASE_URL")
    if not base_url:
        base_url = file_config.get("DECISION_BASE_URL")
    if not base_url:
        base_url = DEFAULT_BASE_URL

    if api_key is None:
        api_key = os.getenv("DECISION_API_KEY", file_config.get("DECISION_API_KEY"))
    model = (os.getenv("DECISION_MODEL", file_config.get("DECISION_MODEL")) or "").strip()
    compress_value = os.getenv("DECISION_COMPRESS", file_config.get("DECISION_COMPRESS"))
    compress = (compress_value or "false").strip().lower()
    if compress not in {"true", "false"}:
        raise ValueError("DECISION_COMPRESS must be true or false")

    ratio_value = os.getenv("DECISION_COMPRESSION_RATIO", file_config.get("DECISION_COMPRESSION_RATIO"))
    strategy = os.getenv("DECISION_COMPRESSION_STRATEGY", file_config.get("DECISION_COMPRESSION_STRATEGY"))
    return ClientConfig(
        base_url=base_url,
        api_key=api_key,
        model=model or None,
        compress=compress == "true",
        compression_ratio=_parse_compression_ratio(ratio_value),
        compression_strategy=(strategy or "").strip() or None,
    )


def _parse_compression_ratio(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        ratio = float(value)
    except ValueError as exc:
        raise ValueError("DECISION_COMPRESSION_RATIO must be a number between 0 and 1") from exc
    if not 0 <= ratio <= 1:
        raise ValueError("DECISION_COMPRESSION_RATIO must be a number between 0 and 1")
    return ratio


def load_benchmark_concurrency() -> int:
    file_value = dotenv_values(ENV_FILE).get(BENCHMARK_CONCURRENCY_ENV)
    value = os.getenv(BENCHMARK_CONCURRENCY_ENV, file_value) or "1"
    try:
        concurrency = int(value)
    except ValueError as exc:
        raise ValueError(f"{BENCHMARK_CONCURRENCY_ENV} must be a positive integer") from exc
    if concurrency < 1:
        raise ValueError(f"{BENCHMARK_CONCURRENCY_ENV} must be a positive integer")
    return concurrency
