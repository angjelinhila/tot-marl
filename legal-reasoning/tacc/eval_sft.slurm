#!/bin/bash
#SBATCH -J totmarl-eval-sft
#SBATCH -A CDA26008
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -o logs/eval_sft-%j.out
#SBATCH -e logs/eval_sft-%j.err
set -euo pipefail
cd "$SCRATCH/tot-marl"
source tacc/env.sh
python -m eval.legalbench_baseline --arm p2a_sft --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --adapter checkpoints/p2a-sft --temperature 0 --batch-size 16
