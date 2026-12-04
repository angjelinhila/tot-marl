#!/bin/bash
#SBATCH -J totmarl-grpo-rn
#SBATCH -A CDA26008
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00
#SBATCH -o logs/grpo_rn-%j.out
#SBATCH -e logs/grpo_rn-%j.err
# Ablation: GRPO on the soundness reward R_N, from the SFT adapters (same init as DPO).
set -euo pipefail
cd "$SCRATCH/tot-marl"
source tacc/env.sh
python train_legalbench.py grpo --reward coherence --init-from checkpoints/p2a-sft \
    --train data/legalbench/train.jsonl --steps 100 --group 8 --max-new-tokens 400 --out checkpoints/abl-grpo-rn
