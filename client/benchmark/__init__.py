"""Run decision benchmarks. Existing callers default to MMDM."""

from pathlib import Path

from .. import DecisionClient
from .interface import Benchmark
from .mmdm import MMDMBenchmark
from .runner import run_benchmark as _run_benchmark

__all__ = ["Benchmark", "MMDMBenchmark", "run_benchmark"]


def run_benchmark(
    client: DecisionClient,
    input_path: Path,
    output_dir: Path,
    *,
    benchmark: Benchmark | None = None,
    model: str | None = None,
    tasks: list[str] | None = None,
    limit: int | None = None,
) -> dict:
    return _run_benchmark(
        client,
        input_path,
        output_dir,
        benchmark=MMDMBenchmark() if benchmark is None else benchmark,
        model=model,
        tasks=tasks,
        limit=limit,
    )
