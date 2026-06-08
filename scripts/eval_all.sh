#!/bin/bash
# Native-active-space ablation + extrapolation evaluation, ACCELERATED:
# molecule-level parallelism via scripts/peval.py (each call saturates the cores),
# plus adjoint-gradient terminal optimization (in the env). Then aggregate.
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate qc_vqe
cd /home/ucas/workspace/QC_base_graph
export PYTHONPATH=src:src/model:scripts:${PYTHONPATH:-}

B=outputs/phase1_20260531_085133
ABL=H2O,CH4,NH3,LiH,HF,C2H2
OOD=CH2O,CO,N2,C2H4,CH4O,C2H6,CO2
PEVAL="python -u scripts/peval.py --workers 14 --opt_method BFGS --max_steps 15 --opt_steps 200"

echo "eval_all(parallel) start $(date)" | tee $B/EVAL_INFO.txt
for seed in 0 1 2; do
  sd=$B/seed$seed
  $PEVAL --hetero_ckpt $sd/hetero_ppo.pt --homo_ckpt $sd/homo_ppo.pt --molecules=$ABL --out $sd/fci_ppo_ablation.json   > $sd/peval_ppo.log 2>&1
  $PEVAL --hetero_ckpt $sd/hetero_bc.pt  --homo_ckpt $sd/homo_bc.pt  --molecules=$ABL --out $sd/fci_bc_ablation.json    > $sd/peval_bc.log  2>&1
  $PEVAL --hetero_ckpt $sd/hetero_ppo.pt --homo_ckpt $sd/homo_ppo.pt --molecules=$OOD --out $sd/fci_extrapolation.json  > $sd/peval_ood.log 2>&1
  echo "seed$seed done $(date)" | tee -a $B/EVAL_INFO.txt
done
python -u scripts/aggregate_results.py --base $B 2>&1 | tee -a $B/EVAL_INFO.txt
echo "EVAL_ALL COMPLETE" | tee -a $B/EVAL_INFO.txt
