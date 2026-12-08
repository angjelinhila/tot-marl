#!/bin/bash
#SBATCH -J totmarl-p3_hearsay
#SBATCH -A CDA26008
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:30:00
#SBATCH -o logs/p3_hearsay-%j.out
#SBATCH -e logs/p3_hearsay-%j.err
# Phase 3: hearsay-targeted SFT from the best adapters, then full evaluation, plus the prompt-definition diagnostic.
# Needs: data/phase3/sft.jsonl (from tools.hearsay_sft), checkpoints/abl-grpo-rn.
# Estimate: SFT on ~700 rows ~5 min; eval 581 at 1200 tokens ~15 min; definition diagnostic (31 rows) ~1 min. Cap 1:30.
set -euo pipefail
cd "$SCRATCH/tot-marl"
source tacc/env.sh
test -f data/phase3/sft.jsonl || { echo "data/phase3/sft.jsonl missing - run tools.hearsay_sft first"; exit 1; }
test -d checkpoints/abl-grpo-rn || { echo "checkpoints/abl-grpo-rn missing"; exit 1; }

# diagnostic first: does the base model improve on hearsay just from seeing the rule's text?
python -m eval.legalbench_baseline --arm p0_hearsay_definition --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --temperature 0 --task hearsay --prompt-variant definition --max-new-tokens 1200

# hearsay SFT on top of the best adapters
python train_legalbench.py sft --data data/phase3/sft.jsonl --init-from checkpoints/abl-grpo-rn \
    --epochs 2 --out checkpoints/p3-hearsay-sft
cp -r checkpoints/p3-hearsay-sft "$WORK/inf385t/tot-marl-keep/" 2>/dev/null || true

# full evaluation, same cap as the other 1200-token arms
python -m eval.legalbench_baseline --arm p3_hearsay_sft_1200 --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --adapter checkpoints/p3-hearsay-sft --temperature 0 \
    --batch-size 16 --max-new-tokens 1200
cp -r eval/history/legalbench "$WORK/inf385t/tot-marl-keep/" 2>/dev/null || true
