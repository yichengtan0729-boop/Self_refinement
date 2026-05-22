"""Run GSM-8K baselines and Counterfactual Gap Repair."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from tqdm import tqdm


if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.gsm.cgr_prompts import (  # noqa: E402
    build_counterfactual_prompt,
    build_full_rewrite_prompt,
    build_initial_cot_prompt,
    build_local_edit_prompt,
    build_self_refine_prompt,
    build_verification_prompt,
)
from src.gsm.cgr_utils import (  # noqa: E402
    VALID_ACTIONS,
    LLMResponse,
    build_policy_features,
    clean_gap,
    extract_final_answer,
    extract_json_object,
    get_llm_backend,
    is_correct,
    load_gsm8k_examples,
    parse_bool_json,
    route_action,
)


class RunStats:
    def __init__(self) -> None:
        self.token_count = 0
        self.has_token_count = False
        self.latency_sec = 0.0
        self.has_latency = False

    def add(self, response: LLMResponse) -> None:
        if response.token_count is not None:
            self.token_count += int(response.token_count)
            self.has_token_count = True
        if response.latency_sec is not None:
            self.latency_sec += float(response.latency_sec)
            self.has_latency = True

    def tokens(self) -> Optional[int]:
        return self.token_count if self.has_token_count else None

    def latency(self) -> Optional[float]:
        return self.latency_sec if self.has_latency else None


def run_example(
    example: Dict[str, str],
    method: str,
    backend,
    max_new_tokens: int,
    temperature: float,
    policy: Optional[Any] = None,
) -> Dict[str, Any]:
    question = example["question"]
    gold = example["gold"]
    stats = RunStats()

    initial_response = backend.generate(
        build_initial_cot_prompt(question),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    stats.add(initial_response)
    initial_solution = initial_response.text
    initial_answer = extract_final_answer(initial_solution)
    initial_correct = is_correct(initial_answer, gold)

    record: Dict[str, Any] = {
        "method": method,
        "question": question,
        "gold": gold,
        "initial_solution": initial_solution,
        "initial_answer": initial_answer,
        "initial_correct": initial_correct,
        "counterfactual_raw": None,
        "counterfactual_problem": None,
        "changed_facts": [],
        "change_type": None,
        "gap_size": None,
        "counterfactual_verified": None,
        "verification_raw": None,
        "selected_action": None,
        "final_solution": initial_solution,
        "final_answer": initial_answer,
        "correct": initial_correct,
        "token_count": None,
        "latency_sec": None,
    }

    if method == "cot":
        record["token_count"] = stats.tokens()
        record["latency_sec"] = stats.latency()
        return record

    if method == "self_refine":
        refine_response = backend.generate(
            build_self_refine_prompt(question, initial_solution),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        stats.add(refine_response)
        final_solution = refine_response.text
        final_answer = extract_final_answer(final_solution)
        record.update(
            {
                "selected_action": "self_refine",
                "final_solution": final_solution,
                "final_answer": final_answer,
                "correct": is_correct(final_answer, gold),
                "token_count": stats.tokens(),
                "latency_sec": stats.latency(),
            }
        )
        return record

    if method not in {"cgr_zero", "cgr_lite"}:
        raise ValueError(f"Unsupported method: {method}")

    cf_response = backend.generate(
        build_counterfactual_prompt(question, initial_solution, initial_answer),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    stats.add(cf_response)
    gap = clean_gap(extract_json_object(cf_response.text))
    cf_problem = gap["minimal_counterfactual_problem"]

    verify_response = backend.generate(
        build_verification_prompt(cf_problem, initial_answer),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    stats.add(verify_response)
    verification = parse_bool_json(verify_response.text)
    verified = verification["is_answer_correct_under_counterfactual"]

    selected_action = route_action(gap, verified)
    policy_record = {
        **record,
        "changed_facts": gap["changed_facts"],
        "change_type": gap["change_type"],
        "gap_size": gap["gap_size"],
        "counterfactual_verified": verified,
        "token_count": stats.tokens(),
    }
    if method == "cgr_lite" and policy is not None:
        selected_action = predict_policy_action(policy, policy_record, default=selected_action)

    final_solution = initial_solution
    if selected_action == "stop":
        final_solution = initial_solution
    elif selected_action == "local_edit":
        repair_response = backend.generate(
            build_local_edit_prompt(
                question=question,
                previous_solution=initial_solution,
                previous_final_answer=initial_answer,
                counterfactual_problem=cf_problem,
                changed_facts=gap["changed_facts"],
                explanation=gap["explanation"],
            ),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        stats.add(repair_response)
        final_solution = repair_response.text
    elif selected_action == "self_refine":
        repair_response = backend.generate(
            build_self_refine_prompt(question, initial_solution),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        stats.add(repair_response)
        final_solution = repair_response.text
    elif selected_action in {"full_rewrite", "fallback_rewrite"}:
        repair_response = backend.generate(
            build_full_rewrite_prompt(question),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        stats.add(repair_response)
        final_solution = repair_response.text
    else:
        selected_action = "fallback_rewrite"
        repair_response = backend.generate(
            build_full_rewrite_prompt(question),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        stats.add(repair_response)
        final_solution = repair_response.text

    final_answer = extract_final_answer(final_solution)
    record.update(
        {
            "counterfactual_raw": cf_response.text,
            "counterfactual_problem": cf_problem,
            "changed_facts": gap["changed_facts"],
            "change_type": gap["change_type"],
            "gap_size": gap["gap_size"],
            "counterfactual_verified": verified,
            "verification_raw": verify_response.text,
            "selected_action": selected_action,
            "final_solution": final_solution,
            "final_answer": final_answer,
            "correct": is_correct(final_answer, gold),
            "token_count": stats.tokens(),
            "latency_sec": stats.latency(),
        }
    )
    return record


def predict_policy_action(policy: Any, record: Dict[str, Any], default: str) -> str:
    try:
        features = build_policy_features(record)
        prediction = policy.predict([features])[0]
        prediction = str(prediction)
        if prediction in VALID_ACTIONS:
            return prediction
    except Exception as exc:
        print(f"Warning: policy prediction failed; using rule routing. Error: {exc}", file=sys.stderr)
    return default


def load_policy(path: Optional[str]) -> Optional[Any]:
    if not path:
        return None
    policy_path = Path(path)
    if not policy_path.exists():
        print(f"Warning: policy_path does not exist; using cgr_zero rules: {policy_path}", file=sys.stderr)
        return None
    try:
        import joblib

        return joblib.load(policy_path)
    except Exception as exc:
        print(f"Warning: failed to load policy; using cgr_zero rules. Error: {exc}", file=sys.stderr)
        return None


def completed_questions(output_path: str) -> set[str]:
    path = Path(output_path)
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            question = row.get("question")
            if question:
                done.add(question)
    return done


def write_jsonl_row(handle, row: Dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GSM-8K CoT, Self-Refine, and CGR methods.")
    parser.add_argument("--backend", choices=["mock", "hf"], default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--method", choices=["cot", "self_refine", "cgr_zero", "cgr_lite"], default="cgr_zero")
    parser.add_argument("--policy_path", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache_path", default=None)
    parser.add_argument("--data_path", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_samples = args.max_samples if args.max_samples >= 0 else None
    examples = load_gsm8k_examples(split=args.split, max_samples=max_samples, data_path=args.data_path)

    backend = get_llm_backend(
        backend=args.backend,
        model_name=args.model,
        load_in_4bit=args.load_in_4bit,
        dtype=args.dtype,
        seed=args.seed,
        cache_path=args.cache_path,
    )
    policy = load_policy(args.policy_path) if args.method == "cgr_lite" else None

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done = completed_questions(args.output_path) if args.resume else set()
    mode = "a" if args.resume and output_path.exists() else "w"

    with output_path.open(mode, encoding="utf-8") as handle:
        for example in tqdm(examples, desc=f"{args.method}:{args.split}"):
            if example["question"] in done:
                continue
            row = run_example(
                example=example,
                method=args.method,
                backend=backend,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                policy=policy,
            )
            write_jsonl_row(handle, row)


if __name__ == "__main__":
    main()
