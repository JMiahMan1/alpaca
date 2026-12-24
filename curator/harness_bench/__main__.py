"""The harness-bench CLI: ``python -m curator.harness_bench``.

Runs one harness-bench task through one or more harnesses and prints a table
with the passes out of the valid runs and the range of seconds.

::

    python -m curator.harness_bench --harness opencode --harness pi \\
        --model <id> --task <name> --runs 3

Only free models are allowed: a route that is not free is refused up front.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from curator.catalog import is_paid
from curator.harness import OpenCodeClient
from curator.pi_client import PiClient

from .runner import TASKS_DIR, run_task

_HARNESSES = {
    "opencode": OpenCodeClient,
    "pi": PiClient,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m curator.harness_bench",
        description="Run harness-bench tasks through one or more harnesses and compare the results.",
    )
    parser.add_argument(
        "--harness",
        action="append",
        required=True,
        choices=list(_HARNESSES),
        help="harness to run (repeatable: --harness opencode --harness pi)",
    )
    parser.add_argument("--model", required=True, help="native model id (must be free)")
    parser.add_argument("--task", required=True, help="task folder name (under curator/harness_bench/tasks/)")
    parser.add_argument("--runs", type=int, default=3, help="number of runs per harness (default: 3)")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=600.0,
        help="per-run time limit in seconds (default: 600)",
    )
    parser.add_argument("--keep-log", action="store_true", help="retain the temp work folder for debugging")
    return parser


def _fmt_seconds(seconds: float) -> str:
    return f"{seconds:.1f}s"


def _range(values: list[float]) -> str:
    if not values:
        return "n/a"
    if len(values) == 1:
        return _fmt_seconds(values[0])
    return f"{_fmt_seconds(min(values))}-{_fmt_seconds(max(values))}"


def _row(harness: str, task: str, model: str, records: list[dict[str, Any]]) -> str:
    valid = [r for r in records if r["result"] != "no_result"]
    passed = sum(1 for r in valid if r["result"] == "passed")
    seconds = [r["seconds"] for r in valid]
    return (
        f"{harness:<10} {task:<24} {len(valid):>4} {passed}/{len(valid):<2} "
        f"{_range(seconds):<22} {_fmt_model(model)}"
    )


def _fmt_model(model: str) -> str:
    return model if len(model) <= 28 else model[:27] + "."


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if is_paid(args.model):
        print(
            f"refusing: {args.model!r} is a paid route; the harness bench only runs free models",
            file=sys.stderr,
        )
        return 2

    task_dir = Path(args.task)
    if not task_dir.is_dir():
        task_dir = TASKS_DIR / args.task
    if not task_dir.is_dir():
        print(f"unknown task {args.task!r}: no such task folder under {TASKS_DIR}", file=sys.stderr)
        return 2

    harnesses = {}
    for name in _HARNESSES:
        if name in set(args.harness):
            harnesses[name] = _HARNESSES[name]()

    print(f"task: {task_dir.name}  model: {args.model}  runs: {args.runs}")
    print()

    overall: dict[str, list[dict[str, Any]]] = {}
    for harness_name, harness in harnesses.items():
        records = []
        for run_index in range(1, args.runs + 1):
            record = run_task(harness, task_dir, args.model, args.time_limit)
            record["run"] = run_index
            records.append(record)
        overall[harness_name] = records

    # Table header
    print(f"{'harness':<10} {'task':<24} {'runs':>4} {'passed':>6} {'seconds':<22} model")
    print("-" * 95)
    for harness_name, records in overall.items():
        valid = [r for r in records if r["result"] != "no_result"]
        passed = sum(1 for r in valid if r["result"] == "passed")
        seconds = [r["seconds"] for r in valid]
        line = (
            f"{harness_name:<10} {task_dir.name:<24} {len(valid):>4} "
            f"{passed}/{len(valid) if valid else 0:<2} "
            f"{_range(seconds):<22} {_fmt_model(args.model)}"
        )
        print(line)
        for record in records:
            note = []
            if record["result"] == "no_result":
                note.append(f"no_result ({record['reason']})")
            if record["reason"] and record["result"] != "no_result":
                note.append(record["reason"])
            if record["files_changed"]:
                note.append("changed: " + ", ".join(record["files_changed"]))
            if record["claimed_success"]:
                note.append("claimed_success=true")
            if note:
                print(f"  run {record['run']}: {record['result']:<10} {'; '.join(note)}")

    print()
    for harness_name, records in overall.items():
        no_result = sum(1 for r in records if r["result"] == "no_result")
        print(f"{harness_name}: {len([r for r in records if r['result'] != 'no_result'])} valid run(s), "
               f"{sum(1 for r in records if r['result'] == 'passed')} passed, "
               f"{no_result} no_result")
    return 0


if __name__ == "__main__":
    sys.exit(main())
