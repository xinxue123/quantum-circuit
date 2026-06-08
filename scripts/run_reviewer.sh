#!/bin/bash
set -u
source ~/miniconda3/etc/profile.d/conda.sh; conda activate qc_vqe
cd /home/ucas/workspace/QC_base_graph
export PYTHONPATH=src:src/model:scripts:${PYTHONPATH:-}
B=outputs/phase1_20260531_085133
H=$B/seed0/hetero_ppo.pt; M=$B/seed0/homo_ppo.pt
PV="python -u scripts/peval.py --hetero_ckpt $H --homo_ckpt $M --opt_method BFGS --workers 16"

QM9_44=$(python3 -c "import sys;sys.path.insert(0,'src');import mol_db;print(','.join(k for k in mol_db.MOL_DB if k.startswith('qm9_') and not k.endswith('_66')))")
QM9_66=$(python3 -c "import sys;sys.path.insert(0,'src');import mol_db;print(','.join(k for k in mol_db.MOL_DB if k.endswith('_66')))")
QM9_SUB=$(python3 -c "import sys;sys.path.insert(0,'src');import mol_db;ks=[k for k in mol_db.MOL_DB if k.startswith('qm9_') and not k.endswith('_66')];print(','.join(ks[:60]))")

echo "REVIEWER-EXP start $(date)"
echo ">> C: 128 QM9 (4,4) chem-acc @26"
$PV --molecules=$QM9_44 --max_steps 26 --opt_steps 300 --out $B/qm9_chemacc.json > $B/rev_C.log 2>&1
echo ">> A: 40 QM9 (6,6) chem-acc @40  $(date)"
$PV --molecules=$QM9_66 --max_steps 40 --opt_steps 300 --out $B/qm9_66_chemacc.json > $B/rev_A.log 2>&1
echo ">> B: policy vs random @budget12  $(date)"
$PV --molecules=$QM9_SUB --max_steps 12 --opt_steps 200 --out $B/qm9_pol12.json > $B/rev_B_pol.log 2>&1
$PV --molecules=$QM9_SUB --max_steps 12 --opt_steps 200 --random --out $B/qm9_rand12.json > $B/rev_B_rand.log 2>&1
echo "REVIEWER-EXP DONE $(date)"
# quick summaries
python3 - <<PY
import json
B="$B"
def rate(f,v="hetero"):
    d=json.load(open(f))["results"]; md=d.get(v,{}); n=len(md); ca=sum(1 for r in md.values() if r["chem_acc_post"]); return ca,n
print("=== SUMMARY ===")
print("(4,4) 128 QM9 hetero chem-acc:", rate(f"{B}/qm9_chemacc.json"))
print("(6,6) 40 QM9 hetero chem-acc:", rate(f"{B}/qm9_66_chemacc.json"))
print("(6,6) 40 QM9 homo   chem-acc:", rate(f"{B}/qm9_66_chemacc.json","homo"))
print("policy @12 chem-acc:", rate(f"{B}/qm9_pol12.json"))
print("random @12 chem-acc:", rate(f"{B}/qm9_rand12.json"))
PY
echo "ALL_SUMMARY_DONE"
