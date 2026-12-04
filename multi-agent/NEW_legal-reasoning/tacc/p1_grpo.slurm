#!/bin/bash
#SBATCH -J totmarl-p1_grpo
#SBATCH -A CDA26008              # from /usr/local/etc/taccinfo (Project balance)
#SBATCH -p gpu-a100-small            # one A100, lowest GPU charge rate
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00
#SBATCH -o logs/p1_grpo-%j.out
#SBATCH -e logs/p1_grpo-%j.err
# Phase 1: GRPO on the verdict label, then evaluate the checkpoint. Expect 2-4 h. Gate: correctness > 0.548.
set -euo pipefail
cd "$SCRATCH/tot-marl"
source tacc/env.sh
python train_legalbench.py grpo --reward label \
    --train data/legalbench/train.jsonl --steps 100 --max-new-tokens 400 --group 8 --out checkpoints/p1-label-grpo
cp -r checkpoints/p1-label-grpo "$WORK/inf385t/tot-marl-keep/"
python -m eval.legalbench_baseline --arm p1_label_grpo --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --adapter checkpoints/p1-label-grpo --temperature 0 --batch-size 16
# $SCRATCH is purged; keep what matters
cp -r eval/history/legalbench "$WORK/inf385t/tot-marl-keep/" 2>/dev/null || true
