"""Prompt builders for GSM-8K Counterfactual Gap Repair."""


def build_initial_cot_prompt(question: str) -> str:
    return f"""Solve the following GSM-8K problem step by step.

Problem:
{question}

End your response with exactly:
Final Answer: <answer>"""


def build_self_refine_prompt(question: str, previous_solution: str) -> str:
    return f"""You are refining a previous GSM-8K solution in the Self-Refine style.

Original question:
{question}

Previous solution:
{previous_solution}

Critique the previous solution carefully. Check the reasoning step by step, identify any misunderstanding of the question or arithmetic mistake, and then provide a revised solution.

End your response with exactly:
Final Answer: <answer>"""


def build_counterfactual_prompt(
    question: str,
    previous_solution: str,
    previous_final_answer: str,
) -> str:
    return f"""Given the original problem, previous solution, and previous final answer, modify the original problem as little as possible so that the previous final answer becomes correct.

Original problem:
{question}

Previous solution:
{previous_solution}

Previous final answer:
{previous_final_answer}

Return a JSON object with exactly these fields:
{{
  "minimal_counterfactual_problem": "...",
  "changed_facts": ["..."],
  "change_type": "none | numeric | logical | constraint | knowledge | ambiguous",
  "gap_size": "none | small | medium | large",
  "explanation": "..."
}}

Important:
- Do not solve the original problem again.
- Do not change the previous final answer.
- Only change the original problem minimally so that the previous final answer becomes correct.
- For GSM-8K, changed_facts will usually be numbers, quantities, or constraints."""


def build_verification_prompt(counterfactual_problem: str, previous_final_answer: str) -> str:
    return f"""Check whether the previous final answer is correct under the counterfactual problem.

Counterfactual problem:
{counterfactual_problem}

Previous final answer:
{previous_final_answer}

Return JSON:
{{
  "is_answer_correct_under_counterfactual": true/false,
  "reason": "..."
}}"""


def build_local_edit_prompt(
    question: str,
    previous_solution: str,
    previous_final_answer: str,
    counterfactual_problem: str,
    changed_facts,
    explanation: str,
) -> str:
    changed_facts_text = "\n".join(f"- {fact}" for fact in changed_facts) or "- none"
    return f"""The previous answer would only be correct under the counterfactual change, but the original problem is different.
Revise only the affected step(s).
Preserve unrelated correct reasoning.

Original problem:
{question}

Previous solution:
{previous_solution}

Previous final answer:
{previous_final_answer}

Counterfactual problem where the previous answer would be correct:
{counterfactual_problem}

Changed facts:
{changed_facts_text}

Gap explanation:
{explanation}

End your response with exactly:
Final Answer: <answer>"""


def build_full_rewrite_prompt(question: str) -> str:
    return f"""The previous solution appears to rely on assumptions that differ substantially from the original problem.
Solve the original problem again from scratch.

Original problem:
{question}

End your response with exactly:
Final Answer: <answer>"""
