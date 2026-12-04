#!/bin/bash
#SBATCH -J totmarl-eval-grpo
#SBATCH -A CDA26008
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:45:00
#SBATCH -o logs/eval_grpo-%j.out
#SBATCH -e logs/eval_grpo-%j.err
set -euo pipefail
cd "$SCRATCH/tot-marl"
source tacc/env.sh
python -m eval.legalbench_baseline --arm abl_grpo_rn_1200 --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --adapter checkpoints/abl-grpo-rn --temperature 0 \
    --batch-size 16 --max-new-tokens 1200
