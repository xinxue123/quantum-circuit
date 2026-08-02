#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/work/home/lihao/workspace/quantum-circuit}"
TARGET="${TARGET:-$ROOT/supplementary/04_baselines/reviewer2_residual_gnn.py}"
SBATCH_FILE="${SBATCH_FILE:-$ROOT/supplementary/04_baselines/run_reviewer2_residual_gnn_earlystop_h100.sbatch}"
LOG_DIR="${LOG_DIR:-$ROOT/logs/reviewer2_residual_gnn}"
PYTHON="${PYTHON:-/work/home/lihao/.conda/envs/python12/bin/python}"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Python executable not found or not executable: $PYTHON" >&2
    exit 1
fi

cd "$ROOT"
mkdir -p "$LOG_DIR"

echo "PYTHON=$PYTHON"
"$PYTHON" - "$TARGET" <<'PY'
from pathlib import Path
import py_compile
import shutil
import sys
from datetime import datetime

path = Path(sys.argv[1]).resolve()
if not path.is_file():
    raise FileNotFoundError(path)

text = path.read_text(encoding="utf-8")
original = text
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = path.with_name(f"{path.name}.pre_earlystop_{stamp}.bak")

# 1) Add the counter after baseline checkpoint initialization.
anchor = '''    best_state = copy.deepcopy(model.state_dict())\n    history = [\n'''
replacement = '''    best_state = copy.deepcopy(model.state_dict())\n    epochs_without_improvement = 0\n    history = [\n'''
if "epochs_without_improvement = 0" not in text:
    if text.count(anchor) != 1:
        raise RuntimeError(
            f"Expected exactly one checkpoint initialization anchor, found {text.count(anchor)}"
        )
    text = text.replace(anchor, replacement, 1)

# 2) Replace checkpoint-selection logic with min-delta + patience accounting.
old_selection = '''        if validation_metrics["mrr"] > best_mrr + 1e-12:\n            best_mrr = validation_metrics["mrr"]\n            best_epoch = epoch\n            best_state = copy.deepcopy(model.state_dict())\n\n'''
new_selection = '''        if (\n            validation_metrics["mrr"]\n            > best_mrr + args.early_stop_min_delta\n        ):\n            best_mrr = validation_metrics["mrr"]\n            best_epoch = epoch\n            best_state = copy.deepcopy(model.state_dict())\n            epochs_without_improvement = 0\n        else:\n            epochs_without_improvement += 1\n\n'''
if old_selection in text:
    text = text.replace(old_selection, new_selection, 1)
elif "args.early_stop_min_delta" not in text:
    raise RuntimeError("Could not find the original checkpoint-selection block")

# 3) Stop after the regular epoch log, so the final epoch is still visible.
print_anchor = '''        print(\n            f"GNN stage={stage} seed={seed} epoch={epoch:03d} "\n            f"loss={record['loss'].get('total', float('nan')):.6f} "\n            f"val_top1={validation_metrics['top1']:.6f} "\n            f"val_mrr={validation_metrics['mrr']:.6f} "\n            f"val_spearman={validation_metrics['mean_spearman']:.6f} "\n            f"best_epoch={best_epoch} alpha={alpha:.5f}",\n            flush=True,\n        )\n\n'''
print_with_stop = print_anchor + '''        if (\n            args.early_stop_patience > 0\n            and epochs_without_improvement\n            >= args.early_stop_patience\n        ):\n            print(\n                f"EARLY_STOP stage={stage} seed={seed} "\n                f"epoch={epoch} best_epoch={best_epoch} "\n                f"best_val_mrr={best_mrr:.6f} "\n                f"patience={args.early_stop_patience}",\n                flush=True,\n            )\n            break\n\n'''
if "EARLY_STOP stage={stage}" not in text:
    if text.count(print_anchor) != 1:
        raise RuntimeError(
            f"Expected exactly one epoch-print anchor, found {text.count(print_anchor)}"
        )
    text = text.replace(print_anchor, print_with_stop, 1)

# 4) Add CLI arguments.
parser_anchor = '''    parser.add_argument("--gradient-clip", type=float, default=5.0)\n    parser.add_argument(\n        "--device",\n'''
parser_replacement = '''    parser.add_argument("--gradient-clip", type=float, default=5.0)\n    parser.add_argument(\n        "--early-stop-patience",\n        type=int,\n        default=20,\n        help="Stop after this many epochs without validation-MRR improvement; 0 disables.",\n    )\n    parser.add_argument(\n        "--early-stop-min-delta",\n        type=float,\n        default=1e-4,\n        help="Minimum validation-MRR increase required to reset early stopping.",\n    )\n    parser.add_argument(\n        "--device",\n'''
if '"--early-stop-patience"' not in text:
    if text.count(parser_anchor) != 1:
        raise RuntimeError(
            f"Expected exactly one parser anchor, found {text.count(parser_anchor)}"
        )
    text = text.replace(parser_anchor, parser_replacement, 1)

if text != original:
    shutil.copy2(path, backup)
    path.write_text(text, encoding="utf-8")
    print(f"PATCHED={path}")
    print(f"BACKUP={backup}")
else:
    print(f"ALREADY_PATCHED={path}")

py_compile.compile(str(path), doraise=True)
print("PY_COMPILE=OK")
PY

cat > "$SBATCH_FILE" <<'EOF_SBATCH'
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
EOF_SBATCH

chmod +x "$SBATCH_FILE"
echo "SBATCH_FILE=$SBATCH_FILE"
sbatch --test-only "$SBATCH_FILE"

if [[ "${1:-}" == "--submit" ]]; then
    JOBID=$(sbatch --parsable "$SBATCH_FILE")
    echo "SUBMITTED_JOBID=$JOBID"
    echo "LOG=$LOG_DIR/earlystop_${JOBID}.out"
else
    echo "Prepared only. Submit with:"
    echo "  sbatch $SBATCH_FILE"
    echo "For 10 seeds:"
    echo "  SEEDS=0,1,2,3,4,5,6,7,8,9 sbatch $SBATCH_FILE"
fi