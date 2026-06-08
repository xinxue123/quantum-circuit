#!/usr/bin/env python3
"""Test whether adding TRIPLE excitations breaks the singles-and-doubles ceiling
on strongly-correlated stretched H6. Triple gate = exp(theta*(T - T^dag)) via the
Jordan-Wigner-transformed anti-Hermitian generator (default.qubit, exact)."""
import sys, json, itertools, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"src/model")); sys.path.insert(0, str(ROOT/"scripts"))
import pennylane as qml
from pennylane import numpy as pnp
from pennylane.fermi import FermiC, FermiA, jordan_wigner
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
import mol_db
CHEM = 1.6

MOL = sys.argv[1] if len(sys.argv) > 1 else "Hchain6_str"
H, nq = mol_db.build_hamiltonian(MOL)
ae = mol_db.MOL_DB[MOL]["ae"]
fci = float(np.real(eigsh(H.sparse_matrix(wire_order=range(nq)).tocsr(), k=1, which="SA", return_eigenvectors=False, tol=1e-9, maxiter=20000)[0]))
hf = qml.qchem.hf_state(ae, nq)
occ = [w for w in range(nq) if hf[w] == 1]; virt = [w for w in range(nq) if hf[w] == 0]
singles, doubles = qml.qchem.excitations(ae, nq)
sd_pool = [("S", tuple(w)) for w in singles] + [("D", tuple(w)) for w in doubles]
# triple generators (JW), precomputed
def triple_gen(i, j, k, a, b, c):
    T = FermiC(a) * FermiC(b) * FermiC(c) * FermiA(k) * FermiA(j) * FermiA(i)
    Td = FermiC(i) * FermiC(j) * FermiC(k) * FermiA(c) * FermiA(b) * FermiA(a)
    return jordan_wigner(T - Td)
triples = []
for oc in itertools.combinations(occ, 3):
    for vi in itertools.combinations(virt, 3):
        triples.append(("T", oc + vi, triple_gen(*oc, *vi)))
print(f"{MOL}: nq={nq} FCI={fci:.5f} | #S+D={len(sd_pool)} #triples={len(triples)}", flush=True)

dev = qml.device("default.qubit", wires=nq)
@qml.qnode(dev)
def energy(params, ops):
    qml.BasisState(np.array(hf), wires=range(nq))
    for p, op in zip(params, ops):
        if op[0] == "S": qml.SingleExcitation(p, wires=list(op[1]))
        elif op[0] == "D": qml.DoubleExcitation(p, wires=list(op[1]))
        else: qml.exp(op[2], p)  # triple: exp(p*(T-Td))
    return qml.expval(H)

def opt(ops, x0):
    if not ops: return np.array([]), float(energy(pnp.array([]), ops))
    r = minimize(lambda x: float(energy(pnp.array(x), ops)), np.asarray(x0, float), method="COBYLA", options={"maxiter": 400, "tol": 1e-7})
    return r.x, float(r.fun)

# 1) S+D ADAPT (gradient, repetition) to convergence
sel, theta = [], []
for it in range(40):
    best, bg = None, -1
    for op in sd_pool:
        x = pnp.array(list(theta) + [0.0], requires_grad=True)
        g = abs(float(np.array(qml.grad(energy)(x, sel + [op]))[-1]))
        if g > bg: bg, best = g, op
    sel.append(best); theta, E = opt(sel, list(theta) + [0.0])
    if abs(E - fci) * 1000 <= CHEM: break
print(f"S+D ceiling: {len(sel)} ops, err={abs(E-fci)*1000:.3f} mHa, chem={abs(E-fci)*1000<=CHEM}", flush=True)

# 2) at the S+D state, screen triples (now non-zero), add best few
for it in range(8):
    best, bg = None, -1
    for op in triples:
        x = pnp.array(list(theta) + [0.0], requires_grad=True)
        g = abs(float(np.array(qml.grad(energy)(x, sel + [op]))[-1]))
        if g > bg: bg, best = g, op
    sel.append(best); theta, E = opt(sel, list(theta) + [0.0])
    err = abs(E - fci) * 1000
    print(f"  +triple {it+1} (wires {best[1]}): err={err:.3f} mHa chem={err<=CHEM}", flush=True)
    if err <= CHEM: break
print(json.dumps({"mol": MOL, "final_err_mHa": err, "chem_acc": bool(err <= CHEM), "n_sd": len(sel)-it-1, "n_triples": it+1}))
