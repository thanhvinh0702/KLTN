"""Run a JSONL benchmark through a DecisionClient and write the results."""

import json
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice
from math import ceil
from pathlib import Path
from statistics import fmean
from time import perf_counter

from tqdm import tqdm

from .. import DecisionClient, DecisionClientError, DecisionTransportError
from ..config.settings import load_benchmark_concurrency
from ..repository.http import DecisionHTTPError
from .interface import Benchmark


def run_benchmark(
    client: DecisionClient,
    input_path: Path,
    output_dir: Path,
    *,
    benchmark: Benchmark,
    model: str | None = None,
    tasks: list[str] | None = None,
    limit: int | None = None,
) -> dict:
    concurrency = load_benchmark_concurrency()
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    summary_path = output_dir / "summary.json"
    if predictions_path.exists() or summary_path.exists():
        raise ValueError("Output already exists. Choose a new --output directory.")

    records = []
    start = perf_counter()
    with input_path.open(encoding="utf-8") as source, predictions_path.open("x", encoding="utf-8") as output:
        total = sum(1 for _ in islice(_read_rows(source, tasks), limit))
        source.seek(0)
        rows = islice(_read_rows(source, tasks), limit)
        results = _evaluate_rows(client, benchmark, rows, model, concurrency)
        with closing(results), tqdm(
            total=total, desc="Benchmark", unit="sample", miniters=1
        ) as progress:
            for record in results:
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                records.append({
                    key: value for key, value in record.items()
                    if key not in {"response", "prompt_before", "prompt_after"}
                })
                progress.update()

    summary = {**benchmark.summarize(records), **_summarize_execution(records)}
    elapsed = perf_counter() - start
    summary.update(
        benchmark=benchmark.name,
        input=str(input_path),
        base_url=client.base_url,
        model=model,
        tasks=tasks,
        limit=limit,
        concurrency=concurrency,
        planned_samples=total,
        wall_seconds=elapsed,
        samples_per_second=len(records) / elapsed,
    )
    with summary_path.open("x", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    return summary


def _read_rows(source, tasks: list[str] | None):
    for line_number, line in enumerate(source, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected a JSON object")
        except ValueError as exc:
            raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
        if not tasks or row.get("task") in tasks:
            yield line_number, row


def _evaluate_rows(
    client: DecisionClient,
    benchmark: Benchmark,
    rows: Iterator[tuple[int, dict]],
    model: str | None,
    concurrency: int,
) -> Iterator[dict]:
    if concurrency == 1:
        for line, row in rows:
            yield _evaluate(client, benchmark, line, row, model)
        return

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        pending = deque(
            executor.submit(_evaluate, client, benchmark, line, row, model)
            for line, row in islice(rows, concurrency)
        )
        # Keep the number of queued requests bounded and write results in input order.
        while pending:
            yield pending.popleft().result()
            next_row = next(rows, None)
            if next_row is not None:
                line, row = next_row
                pending.append(executor.submit(_evaluate, client, benchmark, line, row, model))


def _evaluate(
    client: DecisionClient,
    benchmark: Benchmark,
    line: int,
    row: dict,
    model: str | None,
) -> dict:
    record = {"line": line}
    try:
        record.update(benchmark.metadata(row))
        payload = benchmark.build_request(row)
    except (KeyError, TypeError, ValueError) as exc:
        return {**record, "status": "input_error", "error": str(exc)}

    if model is not None:
        payload = {**payload, "model": model}
    start = perf_counter()
    try:
        response = client.send(payload)
    except (DecisionClientError, TypeError, ValueError) as exc:
        record.update(status="request_error", error=str(exc), latency_ms=(perf_counter() - start) * 1000)
        if isinstance(exc, DecisionHTTPError):
            record.update(error=exc.detail, http_status=exc.status_code)
            _record_prompts(record, exc.prompts)
        elif isinstance(exc, DecisionTransportError):
            record["error_kind"] = "transport"
        return record

    record["latency_ms"] = (perf_counter() - start) * 1000
    _record_prompts(record, response)
    model_response = {
        key: value for key, value in response.items()
        if key not in {"prompt_before", "prompt_after", "usage"}
    }
    usage = response.get("usage")
    if usage is not None:
        record["usage"] = usage
    try:
        record.update(benchmark.score(row, response))
    except (KeyError, TypeError, ValueError) as exc:
        return {**record, "response": model_response, "status": "scoring_error", "error": str(exc)}

    record["status"] = "ok"
    record["response"] = model_response
    _remove_duplicate_answer_fields(model_response, record)
    return record


def _record_prompts(record: dict, response: dict) -> None:
    if "prompt_before" in response:
        record["prompt_before"] = response["prompt_before"]
    if "prompt_after" in response and (
        "prompt_before" not in record or response["prompt_after"] != record["prompt_before"]
    ):
        record["prompt_after"] = response["prompt_after"]


def _remove_duplicate_answer_fields(response: dict, record: dict) -> None:
    answers = response.get("answers")
    if not isinstance(answers, dict) or len(answers) != 1:
        return
    name, answer = next(iter(answers.items()))
    if not isinstance(answer, dict):
        return
    matching_fields = {
        "probabilities": "probabilities",
        "choice": "selected_option_id",
        "confidence": "confidence",
    }
    probabilities = record.get("probabilities")
    if answer.get("type") == "score" and isinstance(probabilities, dict):
        # MMDM maps the score endpoint's numeric indices back to dataset option IDs.
        indexed = {str(index): value for index, value in enumerate(probabilities.values())}
        if answer.get("probabilities") == indexed:
            answer = {key: value for key, value in answer.items() if key != "probabilities"}
    response["answers"] = {
        name: {
            key: value for key, value in answer.items()
            if (field := matching_fields.get(key)) is None or field not in record or value != record[field]
        }
    }


def _summarize_execution(records: list[dict]) -> dict:
    latencies = sorted(r["latency_ms"] for r in records if r["status"] == "ok")
    usage = {}
    for key in ("input_tokens", "output_tokens"):
        values = [
            tokens
            for r in records
            if r["status"] == "ok"
            and isinstance(report := r.get("usage"), dict)
            and type(tokens := report.get(key)) is int
            and tokens >= 0
        ]
        usage[key] = {"total": sum(values) if values else None, "samples": len(values)}
    return {
        "samples": len(records),
        "status_counts": dict(Counter(r["status"] for r in records)),
        "latency_ms": {
            "samples": len(latencies),
            "mean": fmean(latencies) if latencies else None,
            "p95": latencies[ceil(0.95 * len(latencies)) - 1] if latencies else None,
        },
        "usage": usage,
    }
