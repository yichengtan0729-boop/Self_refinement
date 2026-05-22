#!/usr/bin/env bash
set -euo pipefail

MODEL=${1:-Qwen/Qwen2.5-7B-Instruct}

python src/gsm/run_cgr.py --backend hf --model "$MODEL" --method cot --split test --max_samples -1 --output_path data/tasks/gsm/gsm8k_cot_full.jsonl --load_in_4bit --resume

python src/gsm/run_cgr.py --backend hf --model "$MODEL" --method self_refine --split test --max_samples -1 --output_path data/tasks/gsm/gsm8k_self_refine_full.jsonl --load_in_4bit --resume

python src/gsm/run_cgr.py --backend hf --model "$MODEL" --method cgr_zero --split test --max_samples -1 --output_path data/tasks/gsm/gsm8k_cgr_zero_full.jsonl --load_in_4bit --resume

python src/gsm/cgr_summary.py --paths data/tasks/gsm/gsm8k_cot_full.jsonl data/tasks/gsm/gsm8k_self_refine_full.jsonl data/tasks/gsm/gsm8k_cgr_zero_full.jsonl
