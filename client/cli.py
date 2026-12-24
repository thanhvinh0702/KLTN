"""Send a JSON request from the command line."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from . import DecisionClient, DecisionClientError
from .benchmark import run_benchmark


def main() -> int:
    if sys.argv[1:2] == ["run_benchmark"]:
        return _benchmark_command(sys.argv[2:])

    args = _parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("input file must contain a JSON object")
        with DecisionClient() as client:
            start = perf_counter()
            result = client.send(payload)
            elapsed_ms = (perf_counter() - start) * 1000
        response_json = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output is None:
            print(response_json)
        else:
            args.output.write_text(response_json + "\n", encoding="utf-8")
    except (DecisionClientError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"HTTP round-trip: {elapsed_ms:.1f} ms", file=sys.stderr)
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call a System One decision gateway",
        epilog="For batch evaluation, see python3 -m client run_benchmark --help.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).with_name("example.json"),
        help="JSON request file (default: bundled example)",
    )
    parser.add_argument("--output", type=Path, help="Response JSON file (default: stdout)")
    return parser.parse_args()


def _benchmark_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m client run_benchmark",
        description="Evaluate MMDM records through the decision API",
    )
    parser.add_argument("--input", required=True, type=Path, help="MMDM JSONL file")
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    args = parser.parse_args(argv)

    try:
        with DecisionClient() as client:
            summary = run_benchmark(client, args.input, args.output)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Results saved in {args.output}", file=sys.stderr)
    return int(not summary["status_counts"].get("ok"))
