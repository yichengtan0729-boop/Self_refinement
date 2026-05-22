"""Utilities and model backends for GSM-8K Counterfactual Gap Repair."""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


VALID_ACTIONS = {"stop", "local_edit", "full_rewrite", "fallback_rewrite", "self_refine"}
CHANGE_TYPES = {"none", "numeric", "logical", "constraint", "knowledge", "ambiguous"}
GAP_SIZES = {"none", "small", "medium", "large"}


@dataclass
class LLMResponse:
    text: str
    token_count: Optional[int] = None
    latency_sec: Optional[float] = None


class BaseBackend:
    def generate(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        raise NotImplementedError


class MockBackend(BaseBackend):
    """Deterministic toy backend for CPU-only smoke tests."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.seed = seed or 0
        random.seed(self.seed)

    def generate(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        start = time.time()
        lower = prompt.lower()

        if "is_answer_correct_under_counterfactual" in lower:
            text = json.dumps(
                {
                    "is_answer_correct_under_counterfactual": True,
                    "reason": "Mock verification accepts the generated counterfactual.",
                }
            )
        elif "minimal_counterfactual_problem" in lower and "changed_facts" in lower:
            text = json.dumps(self._counterfactual_payload(prompt))
        elif "critique the previous solution" in lower:
            question = _extract_section(prompt, "Original question:")
            answer = self._goldish_answer(question)
            text = (
                "Critique: the previous solution may have missed a quantity or used the wrong base value.\n"
                "Revised solution: recompute directly from the original problem.\n"
                f"Final Answer: {answer}"
            )
        elif "revise only the affected step" in lower:
            question = _extract_section(prompt, "Original problem:")
            answer = self._goldish_answer(question)
            text = (
                "The counterfactual reveals the affected quantity. Keeping the rest of the reasoning, "
                "we correct that step for the original problem.\n"
                f"Final Answer: {answer}"
            )
        elif "solve the original problem again from scratch" in lower:
            question = _extract_section(prompt, "Original problem:")
            answer = self._goldish_answer(question)
            text = f"Solving from scratch with the original facts gives the result.\nFinal Answer: {answer}"
        else:
            question = _extract_section(prompt, "Problem:")
            answer = self._initial_answer(question)
            text = f"Mock step-by-step reasoning for the GSM-8K problem.\nFinal Answer: {answer}"

        token_count = len(text.split())
        return LLMResponse(text=text, token_count=token_count, latency_sec=time.time() - start)

    def _initial_answer(self, question: str) -> str:
        q = question.lower()
        if "janet" in q and "ducks lay 16 eggs" in q:
            return "18"
        if "robe takes 2 bolts" in q:
            return "2"
        if "josh decides to try flipping a house" in q:
            return "65000"
        return "42"

    def _goldish_answer(self, question: str) -> str:
        q = question.lower()
        if "janet" in q and "ducks lay 16 eggs" in q:
            return "18"
        if "robe takes 2 bolts" in q:
            return "3"
        if "josh decides to try flipping a house" in q:
            return "70000"
        return "42"

    def _counterfactual_payload(self, prompt: str) -> Dict[str, Any]:
        question = _extract_section(prompt, "Original problem:")
        previous_answer = _extract_section(prompt, "Previous final answer:").splitlines()[0].strip()
        correct_answer = self._goldish_answer(question)

        if is_correct(previous_answer, correct_answer):
            return {
                "minimal_counterfactual_problem": question,
                "changed_facts": [],
                "change_type": "none",
                "gap_size": "none",
                "explanation": "The previous final answer already matches the original problem.",
            }

        q = question.lower()
        if "robe takes 2 bolts" in q:
            return {
                "minimal_counterfactual_problem": question.replace("half that much white fiber", "no white fiber"),
                "changed_facts": ["half that much white fiber -> no white fiber"],
                "change_type": "numeric",
                "gap_size": "small",
                "explanation": "The previous answer omitted the white fiber.",
            }
        if "josh decides to try flipping a house" in q:
            return {
                "minimal_counterfactual_problem": question.replace("$50,000 in repairs", "$45,000 in repairs"),
                "changed_facts": ["$50,000 in repairs -> $45,000 in repairs"],
                "change_type": "numeric",
                "gap_size": "medium",
                "explanation": "The previous answer uses a different repair cost/base value.",
            }
        return {
            "minimal_counterfactual_problem": question,
            "changed_facts": ["mock fact changed"],
            "change_type": "ambiguous",
            "gap_size": "large",
            "explanation": "Mock fallback counterfactual for an unknown problem.",
        }


class HFBackend(BaseBackend):
    def __init__(
        self,
        model_name: str,
        load_in_4bit: bool = False,
        dtype: str = "float16",
        seed: Optional[int] = None,
        cache_path: Optional[str] = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
        except ImportError as exc:
            raise ImportError(
                "The hf backend requires transformers, torch, accelerate, and optionally bitsandbytes. "
                "Install requirements_cgr.txt before remote GPU runs."
            ) from exc

        if seed is not None:
            set_seed(seed)

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype: {dtype}. Use float16 or bfloat16.")

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_path,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "cache_dir": cache_path,
            "trust_remote_code": True,
        }
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            model_kwargs["torch_dtype"] = dtype_map[dtype]
        else:
            model_kwargs["torch_dtype"] = dtype_map[dtype]

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        start = time.time()
        encoded = self._encode_prompt(prompt)
        input_ids = encoded["input_ids"]
        input_len = input_ids.shape[-1]
        device = self._input_device()
        encoded = {key: value.to(device) for key, value in encoded.items()}

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature

        with self.torch.inference_mode():
            outputs = self.model.generate(**encoded, **gen_kwargs)

        generated_ids = outputs[0][input_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return LLMResponse(
            text=text,
            token_count=int(generated_ids.shape[-1]),
            latency_sec=time.time() - start,
        )

    def _encode_prompt(self, prompt: str) -> Dict[str, Any]:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                encoded = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                )
                if isinstance(encoded, dict):
                    return encoded
            except TypeError:
                pass
            input_ids = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            return {"input_ids": input_ids, "attention_mask": self.torch.ones_like(input_ids)}
        return self.tokenizer(prompt, return_tensors="pt")

    def _input_device(self):
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return self.model.device


def get_llm_backend(
    backend: str,
    model_name: Optional[str] = None,
    load_in_4bit: bool = False,
    dtype: str = "float16",
    seed: Optional[int] = None,
    cache_path: Optional[str] = None,
    **_: Any,
) -> BaseBackend:
    backend = backend.lower()
    if backend == "mock":
        return MockBackend(seed=seed)
    if backend == "hf":
        if not model_name:
            raise ValueError("--model is required for the hf backend.")
        return HFBackend(
            model_name=model_name,
            load_in_4bit=load_in_4bit,
            dtype=dtype,
            seed=seed,
            cache_path=cache_path,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def normalize_answer(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = text.replace(",", "").replace("$", "")
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    text = re.sub(r"[\s\.]+$", "", text)
    return text


def extract_final_answer(text: str) -> str:
    if not text:
        return ""
    matches = re.findall(r"Final\s+Answer\s*:\s*([^\n\r]+)", text, flags=re.IGNORECASE)
    if matches:
        candidate = matches[-1].strip()
        number = _last_number(candidate)
        return normalize_answer(number if number is not None else candidate)

    number = _last_number(text)
    if number is not None:
        return normalize_answer(number)
    return normalize_answer(text)


def extract_json_object(text: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    obj_text = _first_balanced_json_object(raw)
    if obj_text:
        try:
            parsed = json.loads(obj_text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return {
        "minimal_counterfactual_problem": "",
        "changed_facts": [],
        "change_type": "ambiguous",
        "gap_size": "large",
        "explanation": raw[:500],
    }


def parse_bool_json(text: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    parsed: Dict[str, Any] = {}
    try:
        maybe = json.loads(raw)
        if isinstance(maybe, dict):
            parsed = maybe
    except json.JSONDecodeError:
        obj_text = _first_balanced_json_object(raw)
        if obj_text:
            try:
                maybe = json.loads(obj_text)
                if isinstance(maybe, dict):
                    parsed = maybe
            except json.JSONDecodeError:
                parsed = {}

    value = parsed.get("is_answer_correct_under_counterfactual")
    if isinstance(value, bool):
        verified = value
    elif isinstance(value, str) and value.lower() in {"true", "false"}:
        verified = value.lower() == "true"
    else:
        match = re.search(r"\b(true|false)\b", raw, flags=re.IGNORECASE)
        verified = match.group(1).lower() == "true" if match else False

    return {
        "is_answer_correct_under_counterfactual": bool(verified),
        "reason": str(parsed.get("reason", "")),
    }


def gsm8k_gold(answer: Any) -> str:
    if answer is None:
        return ""
    text = str(answer)
    if "####" in text:
        text = text.split("####")[-1]
    return normalize_answer(extract_final_answer(text))


def is_correct(pred: Any, gold: Any) -> bool:
    pred_norm = normalize_answer(pred)
    gold_norm = normalize_answer(gold)
    pred_num = _to_float(pred_norm)
    gold_num = _to_float(gold_norm)
    if pred_num is not None and gold_num is not None:
        return math.isclose(pred_num, gold_num, rel_tol=1e-9, abs_tol=1e-6)
    return pred_norm.lower() == gold_norm.lower()


def route_action(gap: Dict[str, Any], verified: bool) -> str:
    change_type = str(gap.get("change_type", "ambiguous")).strip().lower()
    gap_size = str(gap.get("gap_size", "large")).strip().lower()
    changed_facts = gap.get("changed_facts", [])
    num_changed_facts = len(changed_facts) if isinstance(changed_facts, list) else 0

    if not verified:
        return "fallback_rewrite"
    if change_type == "none" or gap_size == "none":
        return "stop"
    if change_type in ["numeric", "logical"] and gap_size == "small" and num_changed_facts <= 2:
        return "local_edit"
    if change_type == "knowledge":
        return "full_rewrite"
    if gap_size in ["medium", "large"]:
        return "full_rewrite"
    if change_type in ["constraint", "ambiguous"]:
        return "full_rewrite"
    return "local_edit"


def clean_gap(gap: Dict[str, Any]) -> Dict[str, Any]:
    changed_facts = gap.get("changed_facts", [])
    if not isinstance(changed_facts, list):
        changed_facts = [str(changed_facts)] if changed_facts else []
    change_type = str(gap.get("change_type", "ambiguous")).strip().lower()
    gap_size = str(gap.get("gap_size", "large")).strip().lower()
    if change_type not in CHANGE_TYPES:
        change_type = "ambiguous"
    if gap_size not in GAP_SIZES:
        gap_size = "large"
    return {
        "minimal_counterfactual_problem": str(gap.get("minimal_counterfactual_problem", "")),
        "changed_facts": [str(fact) for fact in changed_facts],
        "change_type": change_type,
        "gap_size": gap_size,
        "explanation": str(gap.get("explanation", "")),
    }


def build_policy_features(record: Dict[str, Any]) -> Dict[str, Any]:
    changed_facts = record.get("changed_facts", [])
    if not isinstance(changed_facts, list):
        changed_facts = []
    features: Dict[str, Any] = {
        "change_type": record.get("change_type", "ambiguous") or "ambiguous",
        "gap_size": record.get("gap_size", "large") or "large",
        "num_changed_facts": len(changed_facts),
        "counterfactual_verified": bool(record.get("counterfactual_verified", False)),
    }
    for key in ["initial_correct", "token_count", "initial_token_count", "counterfactual_token_count"]:
        if key in record and record[key] is not None:
            features[key] = record[key]
    return features


def load_gsm8k_examples(split: str = "test", max_samples: Optional[int] = None, data_path: Optional[str] = None) -> List[Dict[str, str]]:
    local_path = Path(data_path or "data/tasks/gsm/gsm.jsonl")
    examples: List[Dict[str, str]]

    if local_path.exists() and split in {"test", "local"}:
        examples = _load_local_gsm_jsonl(local_path)
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            if local_path.exists():
                examples = _load_local_gsm_jsonl(local_path)
            else:
                raise ImportError(
                    "datasets is required for non-local GSM-8K splits. Install requirements_cgr.txt."
                ) from exc
        else:
            dataset = load_dataset("gsm8k", "main", split=split)
            examples = [
                {
                    "question": str(row["question"]),
                    "gold": gsm8k_gold(row["answer"]),
                    "answer": str(row["answer"]),
                }
                for row in dataset
            ]

    if max_samples is not None and max_samples >= 0:
        examples = examples[:max_samples]
    return examples


def safe_divide(num: float, denom: float) -> Optional[float]:
    return num / denom if denom else None


def summarize_counter(values: Iterable[Any]) -> Dict[str, int]:
    return dict(Counter(str(value) for value in values if value not in {None, ""}))


def _load_local_gsm_jsonl(path: Path) -> List[Dict[str, str]]:
    examples = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            question = row.get("question", row.get("input", ""))
            answer = row.get("answer", row.get("target", ""))
            examples.append(
                {
                    "question": str(question),
                    "gold": gsm8k_gold(answer),
                    "answer": str(answer),
                }
            )
    return examples


def _extract_section(prompt: str, marker: str) -> str:
    if marker not in prompt:
        return prompt
    start = prompt.index(marker) + len(marker)
    rest = prompt[start:].strip()
    next_marker = re.search(
        r"\n(?:Original problem|Original question|Previous solution|Previous final answer|Counterfactual problem|Changed facts|Gap explanation|End your response):",
        rest,
    )
    if next_marker:
        rest = rest[: next_marker.start()]
    return rest.strip()


def _last_number(text: str) -> Optional[str]:
    matches = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", str(text))
    return matches[-1] if matches else None


def _to_float(text: str) -> Optional[float]:
    cleaned = normalize_answer(text)
    match = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _first_balanced_json_object(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None
