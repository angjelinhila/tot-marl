# Sourced by every SLURM script and by the idev smoke test.
# Never rely on a login shell remembering these.
export HF_HOME="$WORK/inf385t/hf"
export PIP_CACHE_DIR="$WORK/inf385t/pip"
export HF_HUB_OFFLINE=1          # compute nodes: never try to download; everything is cached
export TOKENIZERS_PARALLELISM=false
module load python3 cuda
source "$WORK/inf385t/venv-totmarl/bin/activate"
cd "$SCRATCH/tot-marl"
echo "host=$(hostname)  job=${SLURM_JOB_ID:-interactive}  cwd=$(pwd)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
