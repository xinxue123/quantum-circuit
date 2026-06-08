#!/bin/bash
# Fast extrapolation eval (BFGS terminal optimizer, ~5x faster than finite-diff Adam,
# verified identical energies). Both variants, 3 seeds, baseline depth (15) and
# deeper circuit (30). CH3OH dropped (identical geometry to CH4O in mol_db).
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate qc_vqe
cd /home/ucas/workspace/QC_base_graph
export PYTHONPATH=src:src/model:scripts:${PYTHONPATH:-}
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3

B=outputs/phase1_20260531_085133
OOD=CH2O,CO,N2,C2H4,CH4O,C2H6,CO2
echo "extrap start $(date)" | tee $B/EXTRAP_INFO.txt
PIDS=(); j=0
for seed in 0 1 2; do
  for D in 15 30; do
    g=$(( (j % 2) * 2 ))
    CUDA_VISIBLE_DEVICES=$g python -u scripts/eval_fci.py \
        --hetero_ckpt "$B/seed$seed/hetero_ppo.pt" --homo_ckpt "$B/seed$seed/homo_ppo.pt" \
        --molecules="$OOD" --device=cuda:0 --eval_eps=1 --max_steps=$D \
        --opt_steps=200 --opt_method=BFGS \
        --out "$B/seed$seed/fci_extrap_d$D.json" > "$B/seed$seed/eval_extrap_d$D.log" 2>&1 &
    PIDS+=($!); echo "launched seed$seed d$D gpu=$g pid=$!"; j=$((j+1))
  done
done
echo "waiting for ${#PIDS[@]} jobs..." | tee -a $B/EXTRAP_INFO.txt
for p in "${PIDS[@]}"; do wait "$p"; done
# main extrapolation table uses baseline depth=15
for seed in 0 1 2; do cp "$B/seed$seed/fci_extrap_d15.json" "$B/seed$seed/fci_extrapolation.json"; done
echo "=== EXTRAP DONE $(date) ===" | tee -a $B/EXTRAP_INFO.txt
python -u scripts/aggregate_results.py --base $B 2>&1 | tee -a $B/EXTRAP_INFO.txt
echo "EXTRAP_ALL COMPLETE" | tee -a $B/EXTRAP_INFO.txt
