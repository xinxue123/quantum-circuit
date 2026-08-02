#!/bin/bash
#SBATCH --job-name=r2_gnn_es
#SBATCH --partition=RTX4090D
#SBATCH --nodelist=gpu86
#SBATCH --gres=gpu:NVIDIAH100PCIe:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/reviewer2_residual_gnn/earlystop_%j.out
#SBATCH --error=logs/reviewer2_residual_gnn/earlystop_%j.err

set -euo pipefail

ROOT="/work/home/lihao/workspace/quantum-circuit"
PYTHON="/work/home/lihao/.conda/envs/python12/bin/python"
cd "$ROOT"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Python executable not found or not executable: $PYTHON" >&2
    exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# Override at submission time, for example:
# SEEDS=0,1,2,3,4,5,6,7,8,9 EPOCHS=120 sbatch <this-file>
SEEDS="${SEEDS:-0,1,2,3,4}"
STAGES="${STAGES:-state_2rdm,state_3rdm,full_context}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-20}"
MIN_DELTA="${MIN_DELTA:-0.0001}"
OUTDIR="${OUTDIR:-outputs/phase1_20260531_085133/reviewer2_residual_gnn_formal_es}"

printf 'HOST=%s\n' "$(hostname)"
printf 'JOB_ID=%s\n' "${SLURM_JOB_ID}"
printf 'SLURM_JOB_GPUS=%s\n' "${SLURM_JOB_GPUS:-unset}"
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
printf 'PYTHON=%s\n' "$PYTHON"
printf 'SEEDS=%s\nSTAGES=%s\nEPOCHS=%s\nPATIENCE=%s\nMIN_DELTA=%s\nOUTDIR=%s\n' \
  "$SEEDS" "$STAGES" "$EPOCHS" "$PATIENCE" "$MIN_DELTA" "$OUTDIR"

nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader

"$PYTHON" - <<'PY'
import torch
import torch_geometric
print("torch:", torch.__version__)
print("torch_geometric:", torch_geometric.__version__)
print("cuda_available:", torch.cuda.is_available())
print("cuda_device_count:", torch.cuda.device_count())
if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable inside Slurm allocation")
print("cuda_device_name:", torch.cuda.get_device_name(0))
PY

"$PYTHON" -u supplementary/04_baselines/reviewer2_residual_gnn.py \
  --source-cache \
  outputs/phase1_20260531_085133/reviewer2_residual_26d_stepnorm_cache.pkl \
  --graph-cache \
  outputs/phase1_20260531_085133/reviewer2_residual_gnn/graph_cache_protocol8.pkl \
  --outdir "$OUTDIR" \
  --stages "$STAGES" \
  --seeds "$SEEDS" \
  --epochs "$EPOCHS" \
  --early-stop-patience "$PATIENCE" \
  --early-stop-min-delta "$MIN_DELTA" \
  --device cuda

echo "STATUS JOB_SUCCESS"
