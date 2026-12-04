#!/bin/bash
# One-time setup on a Lonestar6 LOGIN node. No GPU needed; costs 0 SU.
# Follows the INF 385T convention: environment + caches under $WORK/inf385t,
# the project itself under $SCRATCH/tot-marl.
#
#   bash tacc/setup_env.sh
#
set -euo pipefail

echo "== directories"
mkdir -p "$WORK/inf385t/hf" "$WORK/inf385t/pip" "$WORK/inf385t/tot-marl-keep"
mkdir -p "$SCRATCH/tot-marl/logs" "$SCRATCH/tot-marl/checkpoints" "$SCRATCH/tot-marl/eval/history/legalbench"

echo "== caches redirected off \$HOME (10 GB quota) onto \$WORK"
export HF_HOME="$WORK/inf385t/hf"
export PIP_CACHE_DIR="$WORK/inf385t/pip"

echo "== project venv (separate from the HW0 venv so TRL/PEFT cannot break your coursework env)"
module load python3
PYV=$(python3 -c "import sys;print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "python $PYV"
if python3 -c "import sys; sys.exit(0 if sys.version_info < (3,10) else 1)"; then
  echo "NOTE: Python $PYV. The code is 3.9-compatible, but recent TRL releases need 3.10+."
  echo "      pip will resolve an older TRL; the smoke test will show whether its API matches."
  echo "      If a newer python module exists (module avail python3), prefer it:"
  echo "        module load python3/3.11   (or whatever is listed), delete $WORK/inf385t/venv-totmarl, rerun."
fi
if [ ! -d "$WORK/inf385t/venv-totmarl" ]; then
  python3 -m venv "$WORK/inf385t/venv-totmarl"
fi
source "$WORK/inf385t/venv-totmarl/bin/activate"
pip install --upgrade pip
pip install -r "$SCRATCH/tot-marl/requirements.txt" -r "$SCRATCH/tot-marl/requirements-train.txt"

echo "== data (needs internet; login node is fine)"
cd "$SCRATCH/tot-marl"
python -m tools.legalbench_loader --out data/legalbench

echo "== model weights into the shared HF cache (do this BEFORE any GPU request)"
du -sh "$HF_HOME"
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-4B-Instruct-2507'); print('cached Qwen3-4B-Instruct-2507')
"
du -sh "$HF_HOME"

echo "== tests (CPU only)"
python -m pytest tests -q

echo
echo "Setup complete. Next:  idev smoke test (tacc/smoke.sh), then sbatch tacc/p0_baseline.slurm"
