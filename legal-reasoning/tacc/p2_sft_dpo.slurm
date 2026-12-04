#!/bin/bash
#SBATCH -J totmarl-p2_sft_dpo
#SBATCH -A CDA26008              # from /usr/local/etc/taccinfo (Project balance)
#SBATCH -p gpu-a100-small            # one A100, lowest GPU charge rate
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o logs/p2_sft_dpo-%j.out
#SBATCH -e logs/p2_sft_dpo-%j.err
# Phase 2 steps 2-3: SFT then DPO from the Phase 1 adapters, then evaluate. Compare p2_dpo to p1_label_grpo.
set -euo pipefail
cd "$SCRATCH/tot-marl"
source tacc/env.sh
python train_legalbench.py sft --data data/phase2/sft.jsonl \
    --init-from checkpoints/p1-label-grpo --epochs 1 --out checkpoints/p2a-sft
python train_legalbench.py dpo --data data/phase2/pairs.jsonl \
    --init-from checkpoints/p2a-sft --epochs 1 --beta 0.1 --out checkpoints/p2b-dpo
cp -r checkpoints/p2a-sft checkpoints/p2b-dpo "$WORK/inf385t/tot-marl-keep/"
python -m eval.legalbench_baseline --arm p2_dpo --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --adapter checkpoints/p2b-dpo --temperature 0 --batch-size 16
# $SCRATCH is purged; keep what matters
cp -r eval/history/legalbench "$WORK/inf385t/tot-marl-keep/" 2>/dev/null || true
