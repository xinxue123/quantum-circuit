#!/bin/bash
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate qc_vqe
cd /home/ucas/workspace/QC_base_graph
export PYTHONPATH=src:src/model:scripts:${PYTHONPATH:-}
export OMP_NUM_THREADS=12
B=outputs/phase1_20260531_085133
M66=$(python3 -c "import sys;sys.path.insert(0,'src');import mol_db;print(','.join([k for k in mol_db.MOL_DB if k.endswith('_66')][:12]))")
M88=$(python3 -c "import sys;sys.path.insert(0,'src');import mol_db;print(','.join([k for k in mol_db.MOL_DB if k.endswith('_88')]))")
M88g=$(python3 -c "import sys;sys.path.insert(0,'src');import mol_db;print(','.join([k for k in mol_db.MOL_DB if k.endswith('_88')][:4]))")

echo "SCALING start $(date)"
echo ">> (6,6): graph vs gradient vs random (12 mols)"
python -u scripts/adapt_batch.py --molecules=$M66 --modes=graph,gradient,random --max_ops=40 --out $B/scaling_66.json > src/logs/scaling_66.log 2>&1
echo ">> (8,8): graph vs random (10 mols)  $(date)"
python -u scripts/adapt_batch.py --molecules=$M88 --modes=graph,random --max_ops=40 --out $B/scaling_88.json > src/logs/scaling_88.log 2>&1
echo ">> (8,8): gradient reference (4 mols)  $(date)"
python -u scripts/adapt_batch.py --molecules=$M88g --modes=gradient --max_ops=40 --out $B/scaling_88g.json > src/logs/scaling_88g.log 2>&1
echo "SCALING DONE $(date)"
echo "===== (6,6) ====="; grep -A4 "=== AGGREGATE ===" src/logs/scaling_66.log
echo "===== (8,8) graph/random ====="; grep -A3 "=== AGGREGATE ===" src/logs/scaling_88.log
echo "===== (8,8) gradient ref ====="; grep -A2 "=== AGGREGATE ===" src/logs/scaling_88g.log
echo "SCALING_ALL_DONE"
