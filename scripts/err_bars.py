#!/usr/bin/env python3
"""Quantify the threading-nondeterminism error bar on the (6,6) selector means. Run each
selector over the 30 molecules for K realizations (multithreaded BLAS, so borderline-molecule
variance is sampled) and report mean-of-realization-means +- std across realizations, plus the
per-molecule median-based mean (robust)."""
import os
os.environ.update(OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3")
import sys, json, statistics as st
from collections import defaultdict
from multiprocessing import Pool
sys.path.insert(0, "scripts")
import adapt_compare as A
import mp2_baseline as MB
import rdm_probe as RP
mols = sorted(set(r["mol"] for r in json.load(open("/tmp/canon_snapshot/scaling_66_big.json"))))

def run_sel(sel, mol):
    if sel == "coupling":   r = A.run(mol, "graph", max_ops=40)
    elif sel == "gradient": r = A.run(mol, "gradient", max_ops=40)
    elif sel == "mp2_amp":  r = A.run(mol, "policy", policy_order=MB.mp2_order(mol, "amp"), max_ops=40)
    elif sel == "mp2_energy": r = A.run(mol, "policy", policy_order=MB.mp2_order(mol, "energy"), max_ops=40)
    elif sel == "fci_amp":  r = A.run(mol, "policy", policy_order=RP.amp_order(mol), max_ops=40)
    return r["n_ops"], bool(r["chem"])

def worker(t):
    sel, mol, k = t
    try:
        n, ch = run_sel(sel, mol); return (sel, k, mol, n, ch)
    except Exception as e:
        return (sel, k, mol, None, str(e)[:50])

K = {"coupling": 5, "mp2_amp": 5, "mp2_energy": 5, "fci_amp": 5, "gradient": 3}
tasks = [(sel, mol, k) for sel, kk in K.items() for k in range(kk) for mol in mols]
print(f"{len(tasks)} tasks (selectors x mols x realizations)", flush=True)
with Pool(8) as p:
    res = p.map(worker, tasks, chunksize=1)

per = defaultdict(dict)   # (sel,k) -> {mol: n}
permol = defaultdict(list)  # (sel,mol) -> [n over k]
for sel, k, mol, n, ch in res:
    if isinstance(n, int):
        per[(sel, k)][mol] = n; permol[(sel, mol)].append(n)
print("\nselector      mean+-std(realizations)   mean-of-medians   per-mol max-spread")
out = {}
for sel in K:
    rmeans = [st.mean(per[(sel, k)].values()) for k in range(K[sel]) if per[(sel, k)]]
    medmean = st.mean([st.median(permol[(sel, m)]) for m in mols if permol[(sel, m)]])
    spread = max((max(permol[(sel, m)]) - min(permol[(sel, m)])) for m in mols if permol[(sel, m)])
    out[sel] = dict(mean=round(st.mean(rmeans), 2), std=round(st.pstdev(rmeans), 2) if len(rmeans) > 1 else 0.0,
                    med=round(medmean, 2), maxspread=spread, K=K[sel])
    print(f"  {sel:11s} {out[sel]['mean']:.2f} +- {out[sel]['std']:.2f}        {out[sel]['med']:.2f}            {spread}")
json.dump(out, open("/home/ucas/workspace/QC_base_graph/outputs/phase1_20260531_085133/err_bars_66.json", "w"), indent=2)
print("DONE")
