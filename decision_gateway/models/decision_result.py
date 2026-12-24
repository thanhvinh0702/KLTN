"""Result of forwarding a decision request."""

from dataclasses import dataclass
from typing import Any

from httpx import Response


@dataclass
class DecisionResult:
    upstream: Response
    prompt_before: Any
    prompt_after: Any
