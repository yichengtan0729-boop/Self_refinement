"""Summarize GSM-8K CGR JSONL outputs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.gsm.cgr_utils import safe_divide  # noqa: E402


SUMMARY_PATH = Path("data/tasks/gsm/cgr_summary.csv")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def summarize_file(path: Path) -> Dict[str, Any]:
    rows = load_jsonl(path)
    n = len(rows)
    methods = sorted({str(row.get("method", "")) for row in rows if row.get("method")})
    method = methods[0] if len(methods) == 1 else ",".join(methods)

    correct = sum(1 for row in rows if row.get("correct") is True)
    token_values = [row.get("token_count") for row in rows if isinstance(row.get("token_count"), (int, float))]
    latency_values = [row.get("latency_sec") for row in rows if isinstance(row.get("latency_sec"), (int, float))]
    actions = Counter(str(row.get("selected_action")) for row in rows if row.get("selected_action"))

    initially_wrong = [row for row in rows if row.get("initial_correct") is False]
    corrected = sum(1 for row in initially_wrong if row.get("correct") is True)
    initially_correct = [row for row in rows if row.get("initial_correct") is True]
    broken = sum(1 for row in initially_correct if row.get("correct") is False)

    cgr_rows = [row for row in rows if str(row.get("method", "")).startswith("cgr")]
    cgr_invalid = sum(1 for row in cgr_rows if row.get("counterfactual_verified") is False)

    return {
        "path": str(path),
        "method": method,
        "n": n,
        "accuracy": safe_divide(correct, n),
        "avg_tokens": safe_divide(sum(token_values), len(token_values)),
        "avg_latency": safe_divide(sum(latency_values), len(latency_values)),
        "action_distribution": dict(actions),
        "counterfactual_invalid_rate": safe_divide(cgr_invalid, len(cgr_rows)) if cgr_rows else None,
        "initially_wrong_correction_rate": safe_divide(corrected, len(initially_wrong)),
        "over_refinement_rate": safe_divide(broken, len(initially_correct)),
    }


def fmt_rate(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def print_summary(summary: Dict[str, Any]) -> None:
    print(f"\n{summary['path']}")
    print(f"  method: {summary['method']}")
    print(f"  n: {summary['n']}")
    print(f"  accuracy: {fmt_rate(summary['accuracy'])}")
    print(f"  avg_tokens: {fmt_rate(summary['avg_tokens'])}")
    print(f"  avg_latency: {fmt_rate(summary['avg_latency'])}")
    print(f"  action_distribution: {json.dumps(summary['action_distribution'], sort_keys=True)}")
    print(f"  counterfactual_invalid_rate: {fmt_rate(summary['counterfactual_invalid_rate'])}")
    print(f"  initially_wrong_correction_rate: {fmt_rate(summary['initially_wrong_correction_rate'])}")
    print(f"  over_refinement_rate: {fmt_rate(summary['over_refinement_rate'])}")


def write_csv(summaries: List[Dict[str, Any]], output_path: Path = SUMMARY_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "path",
        "method",
        "n",
        "accuracy",
        "avg_tokens",
        "avg_latency",
        "action_distribution",
        "counterfactual_invalid_rate",
        "initially_wrong_correction_rate",
        "over_refinement_rate",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            row = dict(summary)
            row["action_distribution"] = json.dumps(row["action_distribution"], sort_keys=True)
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize CGR JSONL outputs.")
    parser.add_argument("--paths", nargs="+", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = []
    for raw_path in args.paths:
        path = Path(raw_path)
        if not path.exists():
            print(f"Warning: missing file skipped: {path}", file=sys.stderr)
            continue
        summary = summarize_file(path)
        summaries.append(summary)
        print_summary(summary)
    if summaries:
        write_csv(summaries)
        print(f"\nWrote CSV summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
