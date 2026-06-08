#!/bin/bash
# Phase 1 (ablation: hetero vs homo, 6 small molecules, 3 seeds) +
# Phase 2 baseline (extrapolation to larger molecules).
# CPU-bound (terminal VQE optimization); 6 jobs x 4 threads = 24 cores.
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate qc_vqe
cd /home/ucas/workspace/QC_base_graph
export PYTHONPATH=src:src/model:scripts:${PYTHONPATH:-}
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# ID ablation set = paper's Fig. ablation_results / repo TRAIN_MOLECULES[:6]
ABL_MOLS=H2O,CH4,NH3,LiH,HF,C2H2
# extrapolation = held-out larger systems (more orbitals / bigger active space),
# includes the paper's headline OOD pair CH4O and C2H6.
OOD_MOLS=CH2O,CO,N2,C2H4,CH4O,C2H6,CH3OH,CO2

BASE=outputs/phase1_$(date +%Y%m%d_%H%M%S)
mkdir -p "$BASE"
echo "BASE=$BASE" | tee "$BASE/INFO.txt"
echo "start=$(date)" | tee -a "$BASE/INFO.txt"

GPUS=(0 2 0 2 0 2)
PIDS=()
i=0
for seed in 0 1 2; do
  for variant in hetero homo; do
    g=${GPUS[$i]}
    sdir="$BASE/seed${seed}"
    mkdir -p "$sdir"
    CUDA_VISIBLE_DEVICES=$g python -u scripts/train_one.py \
        --seed "$seed" --variant "$variant" --molecules="$ABL_MOLS" \
        --bc_epochs=40 --ppo_cycles=12 --max_steps=15 --device=cuda:0 \
        --out_dir="$sdir" > "$sdir/train_${variant}.log" 2>&1 &
    PIDS+=($!)
    echo "launched seed=$seed variant=$variant gpu=$g pid=$! -> $sdir/train_${variant}.log"
    i=$((i+1))
  done
done

echo "waiting for ${#PIDS[@]} training jobs..." | tee -a "$BASE/INFO.txt"
FAIL=0
for p in "${PIDS[@]}"; do wait "$p" || FAIL=$((FAIL+1)); done
echo "=== TRAINING DONE (failures=$FAIL) $(date) ===" | tee -a "$BASE/INFO.txt"

# ── FCI evaluation: ablation molecules (BC and PPO checkpoints), per seed ──
for seed in 0 1 2; do
  sdir="$BASE/seed${seed}"
  CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_fci.py \
      --hetero_ckpt "$sdir/hetero_ppo.pt" --homo_ckpt "$sdir/homo_ppo.pt" \
      --molecules="$ABL_MOLS" --device=cuda:0 --eval_eps=2 --max_steps=15 \
      --out "$sdir/fci_ppo_ablation.json" > "$sdir/eval_ppo.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 python -u scripts/eval_fci.py \
      --hetero_ckpt "$sdir/hetero_bc.pt" --homo_ckpt "$sdir/homo_bc.pt" \
      --molecules="$ABL_MOLS" --device=cuda:0 --eval_eps=2 --max_steps=15 \
      --out "$sdir/fci_bc_ablation.json" > "$sdir/eval_bc.log" 2>&1
done
echo "=== ABLATION EVAL DONE $(date) ===" | tee -a "$BASE/INFO.txt"

# ── Extrapolation eval (baseline): each seed's PPO ckpts on larger molecules ──
for seed in 0 1 2; do
  sdir="$BASE/seed${seed}"
  CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_fci.py \
      --hetero_ckpt "$sdir/hetero_ppo.pt" --homo_ckpt "$sdir/homo_ppo.pt" \
      --molecules="$OOD_MOLS" --device=cuda:0 --eval_eps=2 --max_steps=15 \
      --out "$sdir/fci_extrapolation.json" > "$sdir/eval_extrap.log" 2>&1
done
echo "=== EXTRAPOLATION EVAL DONE $(date) ===" | tee -a "$BASE/INFO.txt"
echo "ALL DONE: $BASE" | tee -a "$BASE/INFO.txt"
