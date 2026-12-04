#!/bin/bash
# Interactive smoke test. Run INSIDE an idev session:
#
#   cd $SCRATCH/tot-marl
#   script logs/idev-smoke.txt
#   idev -A {ALLOCATION} -p gpu-a100-small -N 1 -n 1 -t 00:15:00
#   bash tacc/smoke.sh
#   exit ; exit
#
# ~15 instances of Phase 0 and 2 GRPO steps on 8 rows. Catches path, cache,
# CUDA and TRL-version problems before a batch job spends real SU.
set -euo pipefail
source tacc/env.sh
python -m eval.legalbench_baseline --arm smoke --backend hf \
    --model Qwen/Qwen3-4B-Instruct-2507 --temperature 0 --limit 16 --batch-size 8
python train_legalbench.py grpo --reward label --train data/legalbench/train.jsonl \
    --steps 2 --group 4 --limit 8 --out checkpoints/smoke-grpo
echo "SMOKE OK - exit the idev session now; it bills until you do."
