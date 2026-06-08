#!/usr/bin/env python3
"""(10,10)=20-qubit incremental construction with per-step error logging, for either the
training-free coupling (graph) readout or the SUPERVISED learned readout.
Usage: python bigcas_curve2.py <MOL> <mode:graph|learned> <max_ops>"""
import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import mol_db, gym_env_adapt as ge

MOL = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else "graph"
MAXOPS = int(sys.argv[3]) if len(sys.argv) > 3 else 160
base = mol_db.MOL_DB[MOL]
key = f"{MOL}_t1010"
mol_db.MOL_DB[key] = {"symbols": base["symbols"], "coords": base["coords"], "ae": 10, "ao": 10}

import adapt_compare as A
H, nq, fci, hf, pool, energy = A.setup(key)
occ, vir = ge.hf_occ_virt_sets(10, nq)
bk = ge.collect_double_candidates_with_coeff(H, occ, vir)
coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}

if MODE == "graph":
    def score(op):
        return coup.get(tuple(op[1]), coup.get(tuple(sorted(op[1])), 0.0))
    sc = [score(op) for op in pool]
elif MODE == "learned":
    import torch
    A._load_learned(str(ROOT / "outputs/phase1_20260531_085133/readout_model_v2.pt"))
    zc = ge.h_stats_and_adjacency_from_H(H, nq)
    z_w = np.asarray(zc[0], float); cw = np.asarray(zc[1], float)
    mu, sd, m = A._LEARNED["mu"], A._LEARNED["sd"], A._LEARNED["model"]
    sc = []
    for (t, w) in pool:
        if t != "D":
            sc.append(-1e9); continue
        cs = coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
        f = np.array([cs] + [z_w[k] for k in w] + [cw[k] for k in w], float)
        with torch.no_grad():
            sc.append(float(m(torch.tensor((f - mu) / sd, dtype=torch.float32).unsqueeze(0))))
order = list(np.argsort(sc)[::-1])
print(f"{MOL} (10,10) mode={MODE}: nq={nq} FCI={fci:.6f} pool={len(pool)} max_ops={MAXOPS}", flush=True)

sel, theta, curve = [], [], []
t0 = time.time()
for i in order[:MAXOPS]:
    sel.append(pool[i])
    theta, E, fc = A.opt(energy, sel, list(theta) + [0.0])
    err = abs(E - fci) * 1000
    curve.append([len(sel), round(err, 4)])
    print(f"  ops={len(sel):3d} err={err:8.3f} mHa chem={err<=1.6} ({time.time()-t0:.0f}s)", flush=True)
    Path(ROOT / f"outputs/phase1_20260531_085133/curve_{MOL}_{MODE}_1010.json").write_text(
        json.dumps({"mol": MOL, "mode": MODE, "nq": nq, "fci": fci, "pool": len(pool), "curve": curve, "chem": bool(err <= 1.6)}))
    if err <= 1.6:
        break
print(f"DONE {MOL} {MODE}: ops={len(sel)} err={err:.3f} chem={err<=1.6}", flush=True)
