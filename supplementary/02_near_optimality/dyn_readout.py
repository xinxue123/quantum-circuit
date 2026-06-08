#!/usr/bin/env python3
"""Training-free, molecule-agnostic DYNAMIC graph readout. Score each candidate double
excitation by reading the graph only: coupling (excitation edge) times current-state
orbital availability (orbital nodes), with NO trained parameters:
    s(i,j->a,b) = |coupling| * n_i * n_j * (1-n_a) * (1-n_b),   n_k = (1-<Z_k>)/2.
Equals the coupling readout at Hartree-Fock; refines dynamically as the ansatz grows.
Compares, per molecule, the operator count to reach chemical accuracy for the dynamic
readout vs the static coupling readout. Usage: python dyn_readout.py <comma-keys> <max_ops>"""
import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane import numpy as pnp
import adapt_compare as A
import gym_env_adapt as ge
import mol_db
CHEM = 1.6

def occ_qnode(nq, hf, H_dev_wires):
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev)
    def occ(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        return [qml.expval(qml.PauliZ(k)) for k in range(nq)]
    return occ

def run(key, mode, max_ops=130):
    H, nq, fci, hf, pool, energy = A.setup(key)
    ae = mol_db.MOL_DB[key]["ae"]
    occ_set, vir_set = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    didx = [i for i, (t, w) in enumerate(pool) if t == "D"]
    def cval(i):
        w = pool[i][1]; return coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
    occq = occ_qnode(nq, hf, nq)
    sel, theta = [], []
    err = None
    for step in range(max_ops):
        remaining = [i for i in didx if i not in sel]
        if not remaining:
            break
        if mode == "static":
            scores = {i: abs(cval(i)) for i in remaining}
        else:  # dynamic readout
            Z = np.array(occq(pnp.array(theta), [pool[i] for i in sel]), dtype=float) if sel else np.array([1.0 if hf[k] else -1.0 for k in range(nq)])
            n = (1.0 - Z) / 2.0
            def sc(i):
                w = pool[i][1]; occ_w = [x for x in w if hf[x] == 1]; vir_w = [x for x in w if hf[x] == 0]
                f = 1.0
                for x in occ_w: f *= max(n[x], 0.0)
                for x in vir_w: f *= max(1.0 - n[x], 0.0)
                return abs(cval(i)) * f
            scores = {i: sc(i) for i in remaining}
        nxt = max(remaining, key=lambda i: scores[i])
        sel.append(nxt)
        theta, E, fc = A.opt(energy, [pool[i] for i in sel], list(theta) + [0.0])
        err = abs(E - fci) * 1000
        if err <= CHEM:
            return dict(mol=key, mode=mode, n_ops=len(sel), err_mHa=round(err, 3), chem=True)
    return dict(mol=key, mode=mode, n_ops=len(sel), err_mHa=round(err, 3), chem=False)

KEYS = sys.argv[1].split(",") if len(sys.argv) > 1 else [k for k in mol_db.MOL_DB if k.endswith("_66")][:8]
MAXOPS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rows = []
for key in KEYS:
    for mode in ["dynamic", "static"]:
        t = time.time()
        try:
            r = run(key, mode, MAXOPS); r["t"] = round(time.time() - t, 1)
        except Exception as ex:
            r = dict(mol=key, mode=mode, err=str(ex)[:90])
        rows.append(r); print(json.dumps(r), flush=True)
Path(ROOT / "outputs/phase1_20260531_085133/dyn_readout.json").write_text(json.dumps(rows, indent=2))
# summary
dyn = [r for r in rows if r.get("mode") == "dynamic" and "n_ops" in r]
sta = [r for r in rows if r.get("mode") == "static" and "n_ops" in r]
def mean(rs):
    v = [r["n_ops"] for r in rs if r.get("chem")]; return float(np.mean(v)) if v else float("nan")
print(f"\n=== SUMMARY: dynamic mean_ops={mean(dyn):.2f} ({sum(r['chem'] for r in dyn)}/{len(dyn)}) | static mean_ops={mean(sta):.2f} ({sum(r['chem'] for r in sta)}/{len(sta)}) ===", flush=True)
print("WROTE dyn_readout.json", flush=True)
