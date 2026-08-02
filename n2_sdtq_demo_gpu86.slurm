#!/bin/bash
#SBATCH --job-name=n2_sdtq
#SBATCH --partition=RTX4090D
#SBATCH --nodelist=gpu86
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/n2_sdtq_gpu86_%j.out
#SBATCH --error=logs/n2_sdtq_gpu86_%j.err

set -euo pipefail
ROOT=/work/home/lihao/workspace/quantum-circuit
PYTHON=/work/home/lihao/.venvs/operator_selection_review/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
"$PYTHON" -u supplementary/03_strong_correlation/n2_sdtq_demo.py 2.50 80 150 --check-gradient
