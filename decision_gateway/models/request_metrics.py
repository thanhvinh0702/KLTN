"""Track routing, compression, and model usage for one decision request."""

from dataclasses import dataclass


@dataclass
class DecisionRequestMetrics:
    model: str | None = None
    compression_strategy: str | None = None
    compression_ratio: float | None = None
    state_chars_before: int | None = None
    state_chars_after: int | None = None
    compression_ms: float | None = None
    upstream_ms: float | None = None
    input_tokens: int | None = None

    def record_usage(self, body: dict) -> None:
        usage = body.get("usage")
        input_tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        if type(input_tokens) is int:
            self.input_tokens = input_tokens
