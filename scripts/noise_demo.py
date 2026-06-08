#!/usr/bin/env python3
"""Noise robustness (PennyLane default.mixed + finite shots).
The graph-readout SELECTION is classical and requires zero quantum measurements, so it
is immune to both shot and gate noise. We therefore quantify how the *energy* of the
selected, optimised circuit degrades under (i) gate depolarizing noise and (ii) finite
sampling, for representative (4,4) molecules. FCI reference via eigsh."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane import numpy as pnp
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
import mol_db, gym_env_adapt as ge

def build_ansatz(mol, max_ops=12):
    H, nq = mol_db.build_hamiltonian(mol)
    ae = mol_db.MOL_DB[mol]["ae"]
    fci = float(np.real(eigsh(H.sparse_matrix(wire_order=range(nq)).tocsr(), k=1, which="SA",
                              return_eigenvectors=False, tol=1e-9, maxiter=20000)[0]))
    hf = qml.qchem.hf_state(ae, nq)
    s, d = qml.qchem.excitations(ae, nq)
    pool = [("S", tuple(w)) for w in s] + [("D", tuple(w)) for w in d]
    occ, vir = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ, vir)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    def sc(op):
        return coup.get(tuple(op[1]), coup.get(tuple(sorted(op[1])), 0.0))
    order = sorted(range(len(pool)), key=lambda i: -sc(pool[i]))
    devL = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(devL, diff_method="adjoint")
    def en(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for pa, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(pa, wires=list(w))
        return qml.expval(H)
    sel, theta, E = [], [], None
    for i in order:
        sel.append(pool[i])
        r = minimize(lambda x: float(en(pnp.array(x), sel)), np.array(list(theta) + [0.0]),
                     method="BFGS", options={"maxiter": 200})
        theta, E = list(r.x), float(r.fun)
        if abs(E - fci) * 1000 <= 1.6 or len(sel) >= max_ops:
            break
    return H, nq, hf, fci, sel, theta, E

def apply(hf, nq, ops, theta, p=0.0):
    qml.BasisState(np.array(hf), wires=range(nq))
    for pa, (t, w) in zip(theta, ops):
        (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(pa, wires=list(w))
        if p > 0:
            for wi in w:
                qml.DepolarizingChannel(p, wires=wi)

OUT = {}
for mol in ["H2O", "N2"]:
    H, nq, hf, fci, ops, theta, E0 = build_ansatz(mol)
    rec = {"nq": nq, "n_ops": len(ops), "noiseless_err_mHa": round(abs(E0 - fci) * 1000, 4), "depol": {}, "shots": {}}
    # gate depolarizing noise (exact density matrix)
    devm = qml.device("default.mixed", wires=nq)
    for p in [1e-4, 1e-3, 5e-3, 1e-2]:
        @qml.qnode(devm)
        def enm():
            apply(hf, nq, ops, theta, p); return qml.expval(H)
        rec["depol"][f"{p:.0e}"] = round(abs(float(enm()) - fci) * 1000, 3)
    # finite-shot statistical noise (noiseless gates)
    for shots in [1000, 8000]:
        devs = qml.device("default.qubit", wires=nq, shots=shots)
        @qml.qnode(devs)
        def ens():
            apply(hf, nq, ops, theta, 0.0); return qml.expval(H)
        vals = [float(ens()) for _ in range(8)]
        rec["shots"][str(shots)] = [round(np.mean(vals) - fci, 4) * 1000, round(np.std(vals) * 1000, 3)]
    OUT[mol] = rec
    print(mol, json.dumps(rec), flush=True)
Path(ROOT / "outputs/phase1_20260531_085133/noise_demo.json").write_text(json.dumps(OUT, indent=2))
print("WROTE noise_demo.json")
