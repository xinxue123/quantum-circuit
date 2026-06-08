#!/usr/bin/env python3
"""Deterministic (OMP=1) aggregate means for scaling_66 graph/gradient, to check the
paper's tab:scaling means (8.2 / 7.6) are reproduced under bit-deterministic settings."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys, json, statistics as st
from multiprocessing import Pool
sys.path.insert(0, "scripts")
import adapt_compare as A
mols = sorted(set(r["mol"] for r in json.load(open("/tmp/canon_snapshot/scaling_66_big.json"))))
def w(t):
    mol, mode = t
    r = A.run(mol, mode, max_ops=40)
    return (mode, mol, r["n_ops"], bool(r["chem"]))
tasks = [(m, "graph") for m in mols] + [(m, "gradient") for m in mols]
with Pool(16) as p:
    res = p.map(w, tasks, chunksize=1)
for mode in ["graph", "gradient"]:
    ok = [n for (md, mol, n, ch) in res if md == mode and ch]
    print(f"{mode:9s}: {len(ok)}/{len(mols)} chem-acc  mean={st.mean(ok):.2f}+-{st.pstdev(ok):.1f}  (paper: graph 8.2+-5.5, gradient 7.6+-4.9)")
