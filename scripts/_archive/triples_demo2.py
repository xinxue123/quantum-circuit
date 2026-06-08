#!/usr/bin/env python3
"""Tractable triples test on strongly-correlated stretched H6.
Phase A: S+D (UCCSD) optimized on lightning.qubit (fast, adjoint) -> ceiling state.
Phase B: switch to default.qubit ONLY for triple screening (exact matrix-exp gate)
         at the converged S+D state, add the best few triples.
Triple gate = exp(theta*(T - T^dag)) via the JW-transformed anti-Hermitian generator."""
import sys, json, itertools, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane import numpy as pnp
from pennylane.fermi import FermiC, FermiA, jordan_wigner
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
import mol_db
CHEM = 1.6

MOL = sys.argv[1] if len(sys.argv) > 1 else "Hchain6_str"
N_TRIPLES = int(sys.argv[2]) if len(sys.argv) > 2 else 6
H, nq = mol_db.build_hamiltonian(MOL)
ae = mol_db.MOL_DB[MOL]["ae"]
fci = float(np.real(eigsh(H.sparse_matrix(wire_order=range(nq)).tocsr(), k=1, which="SA",
                          return_eigenvectors=False, tol=1e-9, maxiter=20000)[0]))
hf = qml.qchem.hf_state(ae, nq)
occ = [w for w in range(nq) if hf[w] == 1]
virt = [w for w in range(nq) if hf[w] == 0]
singles, doubles = qml.qchem.excitations(ae, nq)
sd_ops = [("S", tuple(w)) for w in singles] + [("D", tuple(w)) for w in doubles]

def triple_gen(i, j, k, a, b, c):
    T = FermiC(a) * FermiC(b) * FermiC(c) * FermiA(k) * FermiA(j) * FermiA(i)
    Td = FermiC(i) * FermiC(j) * FermiC(k) * FermiA(c) * FermiA(b) * FermiA(a)
    return jordan_wigner(T - Td)
triples = [("T", oc + vi, triple_gen(*oc, *vi))
           for oc in itertools.combinations(occ, 3) for vi in itertools.combinations(virt, 3)]
print(f"{MOL}: nq={nq} FCI={fci:.5f} | #S+D={len(sd_ops)} #triples={len(triples)}", flush=True)

def apply(params, ops):
    qml.BasisState(np.array(hf), wires=range(nq))
    for p, op in zip(params, ops):
        if op[0] == "S": qml.SingleExcitation(p, wires=list(op[1]))
        elif op[0] == "D": qml.DoubleExcitation(p, wires=list(op[1]))
        else: qml.exp(op[2], p)

# ---- Phase A: full UCCSD on lightning (fast) ----
devL = qml.device("lightning.qubit", wires=nq)
@qml.qnode(devL, diff_method="adjoint")
def eL(params):
    apply(params, sd_ops); return qml.expval(H)
t0 = time.time()
x0 = pnp.zeros(len(sd_ops), requires_grad=True)
gfn = qml.grad(eL)
res = minimize(lambda x: float(eL(pnp.array(x, requires_grad=True))),
               np.zeros(len(sd_ops)),
               jac=lambda x: np.array(gfn(pnp.array(x, requires_grad=True))),
               method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-11, "gtol": 1e-8})
theta_sd, E_sd = list(res.x), float(res.fun)
print(f"S+D (UCCSD) ceiling: err={abs(E_sd-fci)*1000:.3f} mHa  chem={abs(E_sd-fci)*1000<=CHEM}  ({time.time()-t0:.0f}s)", flush=True)

# ---- Phase B: triples on default.qubit, screened at the S+D state ----
devD = qml.device("default.qubit", wires=nq)
@qml.qnode(devD)
def eD(params, ops):
    apply(params, ops); return qml.expval(H)

sel = list(sd_ops); theta = list(theta_sd); err = abs(E_sd - fci) * 1000
for it in range(N_TRIPLES):
    t1 = time.time(); best, bg = None, -1.0
    base = pnp.array(theta + [0.0], requires_grad=True)
    for op in triples:
        g = abs(float(np.array(qml.grad(eD)(base, sel + [op]))[-1]))
        if g > bg: bg, best = g, op
    sel.append(best)
    r = minimize(lambda x: float(eD(pnp.array(x), sel)), np.array(theta + [0.0]),
                 method="COBYLA", options={"maxiter": 500, "tol": 1e-8})
    theta, E = list(r.x), float(r.fun); err = abs(E - fci) * 1000
    print(f"  +triple {it+1} occ-virt={best[1]} grad={bg:.2e}: err={err:.3f} mHa chem={err<=CHEM} ({time.time()-t1:.0f}s)", flush=True)
    if err <= CHEM: break

print(json.dumps({"mol": MOL, "sd_err_mHa": abs(E_sd-fci)*1000,
                  "final_err_mHa": err, "chem_acc": bool(err <= CHEM),
                  "n_triples_added": it + 1}), flush=True)
