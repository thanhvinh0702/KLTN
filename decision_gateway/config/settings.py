"""Load gateway configuration."""

import os
from math import isfinite
from pathlib import Path

from dotenv import dotenv_values

from ..models.settings import (
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_DATABASE_URL,
    DEFAULT_HCC_CHECKPOINT,
    DEFAULT_HIDCC_ANCHOR_CHECKPOINT,
    DEFAULT_HIDCC_CHECKPOINT,
    DEFAULT_HIDCC_SPEC_ANCHOR_CHECKPOINT,
    DEFAULT_LLMLINGUA_CHECKPOINT,
    DEFAULT_LLMLINGUA_PREFIX_CHECKPOINT,
    DEFAULT_PROVENCE_THRESHOLD,
    DEFAULT_SENTINEL_PROBE,
    DEFAULT_SENTINEL_WINDOW_TOKENS,
    Settings,
)

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_settings() -> Settings:
    config = {**dotenv_values(ENV_FILE), **os.environ}
    timeout = float(config.get("GATEWAY_UPSTREAM_TIMEOUT") or "110")
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("GATEWAY_UPSTREAM_TIMEOUT must be a finite positive number")
    compression_strategy = (config.get("GATEWAY_COMPRESSION_STRATEGY") or "random").strip().lower()
    strategies = (
        "random", "llmlingua2", "llmlingua2-prefix", "lean", "sentinel", "cpc", "provence", "hcc", "hidcc", "hidcc-anchor",
        "hidcc-spec-anchor",
    )
    if compression_strategy not in strategies:
        raise ValueError(f"GATEWAY_COMPRESSION_STRATEGY must be one of: {', '.join(strategies)}")
    try:
        llmlingua_batch_size = int(config.get("GATEWAY_LLMLINGUA_BATCH_SIZE") or "50")
    except ValueError as exc:
        raise ValueError("GATEWAY_LLMLINGUA_BATCH_SIZE must be a positive integer") from exc
    if llmlingua_batch_size < 1:
        raise ValueError("GATEWAY_LLMLINGUA_BATCH_SIZE must be a positive integer")
    try:
        sentinel_window_tokens = int(config.get("GATEWAY_SENTINEL_WINDOW_TOKENS") or DEFAULT_SENTINEL_WINDOW_TOKENS)
    except ValueError as exc:
        raise ValueError("GATEWAY_SENTINEL_WINDOW_TOKENS must be an integer of at least 128") from exc
    if sentinel_window_tokens < 128:
        raise ValueError("GATEWAY_SENTINEL_WINDOW_TOKENS must be an integer of at least 128")
    try:
        provence_threshold = float(config.get("GATEWAY_PROVENCE_THRESHOLD") or DEFAULT_PROVENCE_THRESHOLD)
    except ValueError as exc:
        raise ValueError("GATEWAY_PROVENCE_THRESHOLD must be a number from 0 to 1") from exc
    if not 0 <= provence_threshold <= 1:
        raise ValueError("GATEWAY_PROVENCE_THRESHOLD must be a number from 0 to 1")
    return Settings(
        timeout=timeout,
        compression_strategy=compression_strategy,
        llmlingua_device=(config.get("GATEWAY_LLMLINGUA_DEVICE") or "cpu").strip(),
        llmlingua_batch_size=llmlingua_batch_size,
        llmlingua_checkpoint=(config.get("GATEWAY_LLMLINGUA_CHECKPOINT") or "").strip() or DEFAULT_LLMLINGUA_CHECKPOINT,
        llmlingua_prefix_checkpoint=(
            (config.get("GATEWAY_LLMLINGUA_PREFIX_CHECKPOINT") or "").strip() or DEFAULT_LLMLINGUA_PREFIX_CHECKPOINT
        ),
        lean_device=(config.get("GATEWAY_LEAN_DEVICE") or "").strip() or "cpu",
        sentinel_device=(config.get("GATEWAY_SENTINEL_DEVICE") or "").strip() or "cpu",
        sentinel_window_tokens=sentinel_window_tokens,
        sentinel_probe=(config.get("GATEWAY_SENTINEL_PROBE") or "").strip() or DEFAULT_SENTINEL_PROBE,
        cpc_device=(config.get("GATEWAY_CPC_DEVICE") or "").strip() or "cpu",
        provence_device=(config.get("GATEWAY_PROVENCE_DEVICE") or "").strip() or "cpu",
        provence_threshold=provence_threshold,
        hcc_device=(config.get("GATEWAY_HCC_DEVICE") or "").strip() or "cpu",
        hcc_checkpoint=(config.get("GATEWAY_HCC_CHECKPOINT") or "").strip() or DEFAULT_HCC_CHECKPOINT,
        hidcc_device=(config.get("GATEWAY_HIDCC_DEVICE") or "").strip() or "cpu",
        hidcc_checkpoint=(config.get("GATEWAY_HIDCC_CHECKPOINT") or "").strip() or DEFAULT_HIDCC_CHECKPOINT,
        hidcc_anchor_device=(config.get("GATEWAY_HIDCC_ANCHOR_DEVICE") or "").strip() or "cpu",
        hidcc_anchor_checkpoint=(
            (config.get("GATEWAY_HIDCC_ANCHOR_CHECKPOINT") or "").strip() or DEFAULT_HIDCC_ANCHOR_CHECKPOINT
        ),
        hidcc_spec_anchor_device=(config.get("GATEWAY_HIDCC_SPEC_ANCHOR_DEVICE") or "").strip() or "cpu",
        hidcc_spec_anchor_checkpoint=(
            (config.get("GATEWAY_HIDCC_SPEC_ANCHOR_CHECKPOINT") or "").strip()
            or DEFAULT_HIDCC_SPEC_ANCHOR_CHECKPOINT
        ),
        database_url=config.get("GATEWAY_DATABASE_URL") or DEFAULT_DATABASE_URL,
        admin_password=config.get("GATEWAY_ADMIN_PASSWORD") or DEFAULT_ADMIN_PASSWORD,
    )
