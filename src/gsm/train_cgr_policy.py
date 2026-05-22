"""Train a lightweight CGR action policy from oracle JSONL rows."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.gsm.cgr_utils import build_policy_features  # noqa: E402


def load_oracle_rows(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight CGR policy.")
    parser.add_argument("--oracle_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--model_type", choices=["logistic_regression", "random_forest"], default="logistic_regression")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    oracle_path = Path(args.oracle_path)
    rows = load_oracle_rows(oracle_path)
    if not rows:
        print("Warning: oracle file has no rows; no policy saved.")
        return 0

    features = []
    labels = []
    for row in rows:
        label = row.get("oracle_action")
        if not label:
            continue
        features.append(build_policy_features(row))
        labels.append(str(label))

    counts = Counter(labels)
    if len(counts) < 2:
        print(f"Warning: need at least two oracle classes to train a policy; found {dict(counts)}. No policy saved.")
        return 0
    if min(counts.values()) < 2:
        print(f"Warning: severe class imbalance detected: {dict(counts)}. Training will proceed cautiously.")

    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
    except ImportError as exc:
        print(f"Missing sklearn/joblib dependency: {exc}", file=sys.stderr)
        return 1

    if args.model_type == "random_forest":
        classifier = RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced")
    else:
        classifier = LogisticRegression(max_iter=1000, class_weight="balanced")

    pipeline = make_pipeline(DictVectorizer(sparse=False), classifier)
    try:
        pipeline.fit(features, labels)
    except Exception as exc:
        if args.model_type == "logistic_regression":
            print(f"Warning: logistic regression failed ({exc}); trying random forest.")
            pipeline = make_pipeline(
                DictVectorizer(sparse=False),
                RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced"),
            )
            try:
                pipeline.fit(features, labels)
            except Exception as rf_exc:
                print(f"Warning: random forest also failed ({rf_exc}). No policy saved.")
                return 0
        else:
            print(f"Warning: training failed ({exc}). No policy saved.")
            return 0

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    print(f"Saved CGR-lite policy to {output_path}")
    print(f"Class counts: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
