"""Contract for state compression strategies."""

from typing import Protocol


class CompressionInputError(ValueError):
    """The input exceeds a compression strategy's supported constraints."""


class StateCompressor(Protocol):
    def compress(self, state: str, ratio: float, *, questions: dict | None = None) -> str:
        """Remove a fraction of state text, using named questions when supported."""
        ...
