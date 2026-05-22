#!/usr/bin/env bash
set -euo pipefail

MODEL=${1:-Qwen/Qwen2.5-7B-Instruct}

python src/gsm/run_cgr.py --backend hf --model "$MODEL" --method cot --split test --max_samples 200 --output_path data/tasks/gsm/gsm8k_cot_200.jsonl --load_in_4bit --resume

python src/gsm/run_cgr.py --backend hf --model "$MODEL" --method self_refine --split test --max_samples 200 --output_path data/tasks/gsm/gsm8k_self_refine_200.jsonl --load_in_4bit --resume

python src/gsm/run_cgr.py --backend hf --model "$MODEL" --method cgr_zero --split test --max_samples 200 --output_path data/tasks/gsm/gsm8k_cgr_zero_200.jsonl --load_in_4bit --resume

python src/gsm/cgr_summary.py --paths data/tasks/gsm/gsm8k_cot_200.jsonl data/tasks/gsm/gsm8k_self_refine_200.jsonl data/tasks/gsm/gsm8k_cgr_zero_200.jsonl
