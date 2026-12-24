"""Contract implemented by each benchmark dataset."""

from typing import Protocol


class Benchmark(Protocol):
    """Map JSONL rows to decision requests and benchmark-specific metrics.

    Per-row methods can be called concurrently when benchmark concurrency is
    greater than one. Implementations should keep per-row state local.
    """

    @property
    def name(self) -> str:
        """Name recorded in the run summary."""
        ...

    def metadata(self, row: dict) -> dict:
        """Return fields identifying the sample in the predictions file."""
        ...

    def build_request(self, row: dict) -> dict:
        """Build the request payload. Keep reference answers in the evaluator."""
        ...

    def score(self, row: dict, response: dict) -> dict:
        """Return per-sample metrics from the original row and the response."""
        ...

    def summarize(self, records: list[dict]) -> dict:
        """Aggregate benchmark metrics across all attempts, including errors.

        Records contain the fields returned by metadata and score, plus the
        runner's status, timing, and usage fields. Model responses and prompt snapshots stay on disk.
        """
        ...
