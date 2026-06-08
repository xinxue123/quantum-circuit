#!/usr/bin/env python3
"""Joint S+D+T re-optimization on strongly-correlated stretched H6.
Product UCC ansatz phi = prod_k exp(theta_k A_k) |HF>, all sparse, with an analytic
adjoint gradient (each step = O(N) expm_multiply). A_k for S/D = i * PennyLane gate
generator; A_k for triples = JW(T - T^dag). Triples selected by |<psi_sd|[H,G]|psi_sd>|."""
import sys, json, itertools, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane.fermi import FermiC, FermiA, jordan_wigner
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh, expm_multiply
import mol_db
CHEM = 1.6

MOL = sys.argv[1] if len(sys.argv) > 1 else "Hchain6_str"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 12
H, nq = mol_db.build_hamiltonian(MOL)
ae = mol_db.MOL_DB[MOL]["ae"]
Hs = H.sparse_matrix(wire_order=range(nq)).tocsr().astype(complex)
fci = float(np.real(eigsh(Hs, k=1, which="SA", return_eigenvectors=False, tol=1e-9, maxiter=20000)[0]))
hf = qml.qchem.hf_state(ae, nq)
n = len(hf)
psi_hf = np.zeros(2 ** nq, complex)
psi_hf[int("".join(map(str, hf)), 2)] = 1.0
occ = [w for w in range(nq) if hf[w] == 1]
virt = [w for w in range(nq) if hf[w] == 0]
singles, doubles = qml.qchem.excitations(ae, nq)

def sd_A(kind, wires):
    g = qml.SingleExcitation(0.1, wires=list(wires)) if kind == "S" else qml.DoubleExcitation(0.1, wires=list(wires))
    G = qml.generator(g, format="observable")
    return (1j * G.sparse_matrix(wire_order=range(nq)).tocsr()).astype(complex)

A = [sd_A("S", w) for w in singles] + [sd_A("D", w) for w in doubles]
nsd = len(A)
print(f"{MOL}: nq={nq} FCI={fci:.5f} | #S+D={nsd}", flush=True)

def state(thetas):
    phi = psi_hf.copy()
    for th, Ak in zip(thetas, A):
        phi = expm_multiply(th * Ak, phi)
    return phi

def energy(thetas):
    phi = state(thetas)
    return float(np.real(np.vdot(phi, Hs @ phi)))

def egrad(thetas):
    # forward states
    psis = [psi_hf.copy()]
    for th, Ak in zip(thetas, A):
        psis.append(expm_multiply(th * Ak, psis[-1]))
    phi = psis[-1]
    E = float(np.real(np.vdot(phi, Hs @ phi)))
    c = Hs @ phi
    a = phi
    grad = np.zeros(len(thetas))
    for k in range(len(thetas) - 1, -1, -1):
        grad[k] = 2.0 * np.real(np.vdot(c, A[k] @ a))
        a = expm_multiply(-thetas[k] * A[k], a)
        c = expm_multiply(-thetas[k] * A[k], c)
    return E, grad

# ---- Phase A: optimize S+D (product UCC), get psi_sd ----
t0 = time.time()
res = minimize(lambda x: egrad(x)[0], np.zeros(nsd), jac=lambda x: egrad(x)[1],
               method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-9})
theta_sd = res.x; E_sd = float(res.fun); psi_sd = state(theta_sd)
print(f"S+D (product UCC) ceiling: err={abs(E_sd-fci)*1000:.3f} mHa  ({time.time()-t0:.0f}s)", flush=True)

# ---- Phase B: screen triples by |<psi_sd|[H,G]|psi_sd>|, select top-K ----
def Gtrip(oc, vi):
    i, j, k = oc; aa, bb, cc = vi
    T = FermiC(aa) * FermiC(bb) * FermiC(cc) * FermiA(k) * FermiA(j) * FermiA(i)
    Td = FermiC(i) * FermiC(j) * FermiC(k) * FermiA(cc) * FermiA(bb) * FermiA(aa)
    return jordan_wigner(T - Td).sparse_matrix(wire_order=range(nq)).tocsr().astype(complex)
t1 = time.time(); cand = []
for oc in itertools.combinations(occ, 3):
    for vi in itertools.combinations(virt, 3):
        G = Gtrip(oc, vi)
        grad = abs(np.vdot(psi_sd, Hs @ (G @ psi_sd)) - np.vdot(psi_sd, G @ (Hs @ psi_sd)))
        cand.append((grad, oc + vi, G))
cand.sort(key=lambda t: -t[0])
for g, w, G in cand[:K]:
    A.append(G)
print(f"triples screened={len(cand)} ({time.time()-t1:.0f}s); added top {K}", flush=True)

# ---- Phase C: JOINT re-optimization of S+D + K triples ----
t2 = time.time()
x0 = np.concatenate([theta_sd, np.zeros(K)])
res2 = minimize(lambda x: egrad(x)[0], x0, jac=lambda x: egrad(x)[1],
                method="L-BFGS-B", options={"maxiter": 800, "ftol": 1e-12, "gtol": 1e-9})
err = abs(float(res2.fun) - fci) * 1000
print(f"JOINT S+D+{K}T: err={err:.3f} mHa chem={err<=CHEM}  ({time.time()-t2:.0f}s)", flush=True)
print(json.dumps({"mol": MOL, "sd_err_mHa": round(abs(E_sd-fci)*1000, 3),
                  "joint_err_mHa": round(err, 3), "chem_acc": bool(err <= CHEM),
                  "n_triples": K}), flush=True)
