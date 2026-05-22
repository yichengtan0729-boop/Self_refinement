"""Build a small oracle action dataset for CGR-lite policy training."""

from __future__ import annotations

import argparse
import json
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
    LLMResponse,
    clean_gap,
    extract_final_answer,
    extract_json_object,
    get_llm_backend,
    is_correct,
    load_gsm8k_examples,
    parse_bool_json,
)


ACTIONS = ["stop", "local_edit", "full_rewrite", "self_refine"]


def response_cost(response: Optional[LLMResponse]) -> int:
    if response is None or response.token_count is None:
        return 0
    return int(response.token_count)


def run_action(
    action: str,
    backend,
    question: str,
    gold: str,
    initial_solution: str,
    initial_answer: str,
    gap: Dict[str, Any],
    max_new_tokens: int,
    temperature: float,
) -> Dict[str, Any]:
    response: Optional[LLMResponse] = None
    if action == "stop":
        final_solution = initial_solution
    elif action == "local_edit":
        response = backend.generate(
            build_local_edit_prompt(
                question=question,
                previous_solution=initial_solution,
                previous_final_answer=initial_answer,
                counterfactual_problem=gap["minimal_counterfactual_problem"],
                changed_facts=gap["changed_facts"],
                explanation=gap["explanation"],
            ),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        final_solution = response.text
    elif action == "full_rewrite":
        response = backend.generate(
            build_full_rewrite_prompt(question),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        final_solution = response.text
    elif action == "self_refine":
        response = backend.generate(
            build_self_refine_prompt(question, initial_solution),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        final_solution = response.text
    else:
        raise ValueError(f"Unsupported oracle action: {action}")

    final_answer = extract_final_answer(final_solution)
    token_count = response_cost(response)
    latency_sec = response.latency_sec if response is not None else 0.0
    return {
        "final_solution": final_solution,
        "final_answer": final_answer,
        "correct": is_correct(final_answer, gold),
        "token_count": token_count,
        "latency_sec": latency_sec,
    }


def build_oracle_row(
    example: Dict[str, str],
    backend,
    lambda_tokens: float,
    max_new_tokens: int,
    temperature: float,
) -> Dict[str, Any]:
    question = example["question"]
    gold = example["gold"]

    initial_response = backend.generate(
        build_initial_cot_prompt(question),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    initial_solution = initial_response.text
    initial_answer = extract_final_answer(initial_solution)
    initial_correct = is_correct(initial_answer, gold)

    cf_response = backend.generate(
        build_counterfactual_prompt(question, initial_solution, initial_answer),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    gap = clean_gap(extract_json_object(cf_response.text))
    verify_response = backend.generate(
        build_verification_prompt(gap["minimal_counterfactual_problem"], initial_answer),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    verification = parse_bool_json(verify_response.text)
    verified = verification["is_answer_correct_under_counterfactual"]

    action_results: Dict[str, Any] = {}
    best_action = ACTIONS[0]
    best_utility = float("-inf")
    for action in ACTIONS:
        result = run_action(
            action=action,
            backend=backend,
            question=question,
            gold=gold,
            initial_solution=initial_solution,
            initial_answer=initial_answer,
            gap=gap,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        utility = (1.0 if result["correct"] else 0.0) - lambda_tokens * result["token_count"]
        result["utility"] = utility
        action_results[action] = result
        if utility > best_utility:
            best_action = action
            best_utility = utility

    return {
        "question": question,
        "gold": gold,
        "initial_solution": initial_solution,
        "initial_answer": initial_answer,
        "initial_correct": initial_correct,
        "initial_token_count": initial_response.token_count,
        "counterfactual_raw": cf_response.text,
        "counterfactual_problem": gap["minimal_counterfactual_problem"],
        "changed_facts": gap["changed_facts"],
        "change_type": gap["change_type"],
        "gap_size": gap["gap_size"],
        "counterfactual_verified": verified,
        "verification_raw": verify_response.text,
        "counterfactual_token_count": cf_response.token_count,
        "verification_token_count": verify_response.token_count,
        "action_results": action_results,
        "oracle_action": best_action,
        "oracle_utility": best_utility,
    }


def completed_questions(path: Path) -> set[str]:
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
            if row.get("question"):
                done.add(row["question"])
    return done


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a CGR oracle action dataset.")
    parser.add_argument("--backend", choices=["mock", "hf"], default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max_samples", type=int, default=300)
    parser.add_argument("--lambda_tokens", type=float, default=0.0005)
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

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done = completed_questions(output_path) if args.resume else set()
    mode = "a" if args.resume and output_path.exists() else "w"
    with output_path.open(mode, encoding="utf-8") as handle:
        for example in tqdm(examples, desc=f"oracle:{args.split}"):
            if example["question"] in done:
                continue
            row = build_oracle_row(
                example=example,
                backend=backend,
                lambda_tokens=args.lambda_tokens,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()


if __name__ == "__main__":
    main()
