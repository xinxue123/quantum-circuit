#!/bin/bash
# Complete from-scratch re-run (deterministic phases A-C), run inside tmux.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate qc_vqe
cd /home/ucas/workspace/QC_base_graph
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
B=outputs/phase1_20260531_085133
SNAP=/tmp/canon_snapshot
L44=$(python3 -c "import json;d=json.load(open('$SNAP/adapt_44.json'));print(','.join(sorted(set(r['mol'] for r in d))))")
L66=$(python3 -c "import json;d=json.load(open('$SNAP/scaling_66_big.json'));print(','.join(sorted(set(r['mol'] for r in d))))")
L129=$(python3 -c "import json,glob;m=set();[m.update(r['mol'] for r in json.load(open(f)) if isinstance(r,dict) and r.get('mol','').endswith('_66')) for f in ['$SNAP/traj_66_full.json']]; m|={r['mol'] for r in json.load(open('$SNAP/scaling_66_big.json'))}; print(','.join(sorted(m)))")
echo "START $(date)  | (4,4):$(echo $L44|tr ',' ' '|wc -w) mols, (6,6):$(echo $L66|tr ',' ' '|wc -w) mols"

echo "===== PHASE A: deterministic engine (graph/gradient/random) ====="
python3 scripts/rerun_engine.py

echo "===== PHASE B: deterministic scripts ====="
echo "[cc]";    python3 scripts/cc_baseline.py        >/dev/null 2>&1 && echo ok
echo "[map]";   python3 scripts/map_demo.py           >/dev/null 2>&1 && echo ok
echo "[noise]"; python3 scripts/noise_demo.py         >/dev/null 2>&1 && echo ok
echo "[dqas]";  python3 scripts/dqas_demo.py          >/dev/null 2>&1 && echo ok
for a in "H2O 4 4" "H2O 6 6" "N2 4 4" "N2 6 6" "CO 4 4" "CH2O 6 6"; do
  echo "[basis $a]"; python3 scripts/basis_demo.py $a cc-pvdz >/dev/null 2>&1 && echo ok
done
echo "[mp2_44]"; python3 scripts/mp2_baseline.py --mols $L44 --max_ops 20 --out $B/mp2_44.json >/dev/null 2>&1 && echo ok
echo "[mp2_66]"; python3 scripts/mp2_baseline.py --mols $L66 --max_ops 40 --out $B/mp2_66.json >/dev/null 2>&1 && echo ok
echo "[fci_amp_66]"; python3 scripts/rdm_probe.py --mols $L66 --max_ops 50 --out $B/fci_amp_66.json >/dev/null 2>&1 && echo ok
echo "[sdtq]"; python3 scripts/sdtq_demo.py Hchain6_str 80 150 2>&1 | grep -E 'S\+D|err'

echo "===== PHASE C: 2-RDM investigation ====="
echo "[build_2rdm]"; python3 scripts/build_2rdm_data.py "$L129" 2>&1 | tail -1
echo "[cholesky]";   python3 scripts/train_cholesky_2rdm.py 2>&1 | tail -2
echo "[set]";        python3 scripts/set_residual.py 2>&1 | tail -1 && python3 scripts/set_eval.py 2>&1 | tail -2
echo "[seq]";        python3 scripts/retrain_residual_seq.py 2>&1 | tail -1
echo "[tn]";         python3 scripts/tn_truncation.py 2>&1 | tail -3

echo "===== ALL DETERMINISTIC PHASES DONE $(date) ====="
