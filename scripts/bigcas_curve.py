#!/usr/bin/env python3
"""Relax the operator budget at (10,10)=20 qubits and log the FULL error-vs-ops curve,
to distinguish a budget limit (error still descending) from a selection-quality plateau.
Reuses the validated adapt_compare setup/opt (lightning, adjoint) and the coupling
(graph) readout ordering. Usage: python bigcas_curve.py <MOL> <max_ops>"""
import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import mol_db, gym_env_adapt as ge

MOL = sys.argv[1]; MAXOPS = int(sys.argv[2]) if len(sys.argv) > 2 else 120
base = mol_db.MOL_DB[MOL]
key = f"{MOL}_t1010"
mol_db.MOL_DB[key] = {"symbols": base["symbols"], "coords": base["coords"], "ae": 10, "ao": 10}

import adapt_compare as A
H, nq, fci, hf, pool, energy = A.setup(key)
occ, vir = ge.hf_occ_virt_sets(10, nq)
bk = ge.collect_double_candidates_with_coeff(H, occ, vir)
coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
def score(op):
    return coup.get(tuple(op[1]), coup.get(tuple(sorted(op[1])), 0.0))
order = sorted(range(len(pool)), key=lambda i: -score(pool[i]))
print(f"{MOL} (10,10): nq={nq} FCI={fci:.6f} pool={len(pool)} max_ops={MAXOPS}", flush=True)

sel, theta = [], []
curve = []
t0 = time.time()
for i in order[:MAXOPS]:
    sel.append(pool[i])
    theta, E, fc = A.opt(energy, sel, list(theta) + [0.0])
    err = abs(E - fci) * 1000
    curve.append([len(sel), round(err, 4)])
    print(f"  ops={len(sel):3d} err={err:8.3f} mHa  chem={err<=1.6}  ({time.time()-t0:.0f}s)", flush=True)
    Path(ROOT / f"outputs/phase1_20260531_085133/curve_{MOL}_1010.json").write_text(
        json.dumps({"mol": MOL, "nq": nq, "fci": fci, "pool": len(pool), "curve": curve,
                    "chem": bool(err <= 1.6)}))
    if err <= 1.6:
        break
print(f"DONE {MOL}: final ops={len(sel)} err={err:.3f} chem={err<=1.6}", flush=True)
