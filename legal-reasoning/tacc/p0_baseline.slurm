#!/bin/bash
#SBATCH -J totmarl-p0_baseline
#SBATCH -A CDA26008              # from /usr/local/etc/taccinfo (Project balance)
#SBATCH -p gpu-a100-small            # one A100, lowest GPU charge rate
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -o logs/p0_baseline-%j.out
#SBATCH -e logs/p0_baseline-%j.err
# Phase 0: zero-shot floor for the model we train. ~10-15 min batched. ~0.25-0.5 SU.
set -euo pipefail
cd "$SCRATCH/tot-marl"
source tacc/env.sh
python -m eval.legalbench_baseline --arm p0_qwen --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --temperature 0 --batch-size 16
# $SCRATCH is purged; keep what matters
cp -r eval/history/legalbench "$WORK/inf385t/tot-marl-keep/" 2>/dev/null || true
