#!/usr/bin/env python3
"""Fast triples test on strongly-correlated stretched H6.
Phase A: S+D (UCCSD) optimized on lightning.qubit -> ceiling state vector psi_sd.
Phase B: rank all triples by the ADAPT selection gradient |<psi|[H,G_T]|psi>| (pure
         sparse linear algebra, no gate / autograd), select the top-K, then optimize
         E(theta)=<phi|H|phi>, phi = prod exp(theta_t G_t) psi_sd via expm_multiply.
Triple generator G_T = JW(T - T^dag) (anti-Hermitian)."""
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
from scipy.sparse.linalg import eigsh, expm_multiply
import mol_db
CHEM = 1.6

MOL = sys.argv[1] if len(sys.argv) > 1 else "Hchain6_str"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 8
H, nq = mol_db.build_hamiltonian(MOL)
ae = mol_db.MOL_DB[MOL]["ae"]
Hs = H.sparse_matrix(wire_order=range(nq)).tocsr().astype(complex)
fci = float(np.real(eigsh(Hs, k=1, which="SA", return_eigenvectors=False, tol=1e-9, maxiter=20000)[0]))
hf = qml.qchem.hf_state(ae, nq)
occ = [w for w in range(nq) if hf[w] == 1]
virt = [w for w in range(nq) if hf[w] == 0]
singles, doubles = qml.qchem.excitations(ae, nq)
sd_ops = [("S", tuple(w)) for w in singles] + [("D", tuple(w)) for w in doubles]
print(f"{MOL}: nq={nq} FCI={fci:.5f} | #S+D={len(sd_ops)}", flush=True)

# ---- Phase A: UCCSD on lightning, return the converged state vector ----
devL = qml.device("lightning.qubit", wires=nq)
@qml.qnode(devL, diff_method="adjoint")
def eL(params):
    qml.BasisState(np.array(hf), wires=range(nq))
    for p, op in zip(params, sd_ops):
        (qml.SingleExcitation if op[0] == "S" else qml.DoubleExcitation)(p, wires=list(op[1]))
    return qml.expval(H)
@qml.qnode(devL)
def stateL(params):
    qml.BasisState(np.array(hf), wires=range(nq))
    for p, op in zip(params, sd_ops):
        (qml.SingleExcitation if op[0] == "S" else qml.DoubleExcitation)(p, wires=list(op[1]))
    return qml.state()
t0 = time.time()
gfn = qml.grad(eL)
res = minimize(lambda x: float(eL(pnp.array(x, requires_grad=True))), np.zeros(len(sd_ops)),
               jac=lambda x: np.array(gfn(pnp.array(x, requires_grad=True))),
               method="L-BFGS-B", options={"maxiter": 800, "ftol": 1e-12, "gtol": 1e-9})
theta_sd, E_sd = res.x, float(res.fun)
psi = np.asarray(stateL(pnp.array(theta_sd)), complex).ravel()
print(f"S+D (UCCSD) ceiling: err={abs(E_sd-fci)*1000:.3f} mHa  ({time.time()-t0:.0f}s)", flush=True)

# ---- Phase B: rank triples by |<psi|[H,G]|psi>|, sparse ----
def Gmat(oc, vi):
    i, j, k = oc; a, b, c = vi
    T = FermiC(a) * FermiC(b) * FermiC(c) * FermiA(k) * FermiA(j) * FermiA(i)
    Td = FermiC(i) * FermiC(j) * FermiC(k) * FermiA(c) * FermiA(b) * FermiA(a)
    return jordan_wigner(T - Td).sparse_matrix(wire_order=range(nq)).tocsr().astype(complex)
t1 = time.time()
cand = []
for oc in itertools.combinations(occ, 3):
    for vi in itertools.combinations(virt, 3):
        G = Gmat(oc, vi)
        grad = abs(np.vdot(psi, Hs @ (G @ psi)) - np.vdot(psi, G @ (Hs @ psi)))  # |<psi|[H,G]|psi>|
        cand.append((grad, oc + vi, G))
cand.sort(key=lambda t: -t[0])
sel = cand[:K]
print(f"triples screened={len(cand)} ({time.time()-t1:.0f}s); top grads=" +
      ", ".join(f"{g:.2e}" for g, _, _ in sel[:5]), flush=True)

# ---- final optimization over the K selected triple angles (S+D frozen) ----
Gs = [G for _, _, G in sel]
def energy(theta):
    phi = psi.copy()
    for th, G in zip(theta, Gs):
        phi = expm_multiply((th) * G, phi)
    return float(np.real(np.vdot(phi, Hs @ phi)))
best_err = abs(E_sd - fci) * 1000
for kk in range(1, K + 1):
    r = minimize(lambda x: energy(x), np.zeros(kk), method="BFGS",
                 options={"maxiter": 300, "gtol": 1e-8})
    err = abs(r.fun - fci) * 1000
    print(f"  +{kk} triples: err={err:.3f} mHa chem={err<=CHEM}", flush=True)
    best_err = min(best_err, err)
    if err <= CHEM:
        break
print(json.dumps({"mol": MOL, "sd_err_mHa": round(abs(E_sd-fci)*1000, 3),
                  "final_err_mHa": round(err, 3), "chem_acc": bool(err <= CHEM),
                  "n_triples": kk}), flush=True)
