#!/bin/bash
#SBATCH -J totmarl-p2_sample
#SBATCH -A CDA26008              # from /usr/local/etc/taccinfo (Project balance)
#SBATCH -p gpu-a100-small            # one A100, lowest GPU charge rate
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o logs/p2_sample-%j.out
#SBATCH -e logs/p2_sample-%j.err
# Phase 2 step 1: 1354 x 8 samples from the Phase 1 model on TRAIN, then build SFT targets + DPO pairs.
# Prints progress every 5 batches and checkpoints raw completions every 20; if it times out, resubmitting
# the SAME arm name resumes from the partial file instead of starting over.
set -euo pipefail
cd "$SCRATCH/tot-marl"
source tacc/env.sh
python -m eval.legalbench_baseline --arm p1_samples --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --adapter checkpoints/p1-label-grpo \
    --data data/legalbench/train.jsonl --n 8 --temperature 1.0 --batch-size 32 --max-new-tokens 400
python -m tools.build_pairs --arm eval/history/legalbench/p1_samples.json \
    --instances data/legalbench/train.jsonl --out data/phase2
cp -r data/phase2 "$WORK/inf385t/tot-marl-keep/"
# $SCRATCH is purged; keep what matters
cp -r eval/history/legalbench "$WORK/inf385t/tot-marl-keep/" 2>/dev/null || true
