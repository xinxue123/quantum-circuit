#!/usr/bin/env python3
"""Does extending the SAME framework to QUADRUPLES (UCCSDTQ) reach chemical accuracy
on strongly-correlated stretched H6? Generic k-fold excitation generator, sparse,
analytic adjoint gradient. Pipeline: S+D -> +top triples (joint) -> +top quadruples (joint)."""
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
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 80    # triples to keep
NQ = int(sys.argv[3]) if len(sys.argv) > 3 else 120   # quadruples to keep
H, nq = mol_db.build_hamiltonian(MOL); ae = mol_db.MOL_DB[MOL]["ae"]
Hs = H.sparse_matrix(wire_order=range(nq)).tocsr().astype(complex)
fci = float(np.real(eigsh(Hs, k=1, which="SA", return_eigenvectors=False, tol=1e-9, maxiter=20000)[0]))
hf = qml.qchem.hf_state(ae, nq)
psi_hf = np.zeros(2 ** nq, complex); psi_hf[int("".join(map(str, hf)), 2)] = 1.0
occ = [w for w in range(nq) if hf[w] == 1]; virt = [w for w in range(nq) if hf[w] == 0]
singles, doubles = qml.qchem.excitations(ae, nq)
def sd_A(kind, wires):
    g = qml.SingleExcitation(0.1, wires=list(wires)) if kind == "S" else qml.DoubleExcitation(0.1, wires=list(wires))
    return (1j * qml.generator(g, format="observable").sparse_matrix(wire_order=range(nq)).tocsr()).astype(complex)
A = [sd_A("S", w) for w in singles] + [sd_A("D", w) for w in doubles]
print(f"{MOL}: nq={nq} FCI={fci:.5f} #S+D={len(A)}", flush=True)

def genk(oc, vi):  # creation on virt (asc), annihilation on occ (desc)
    op = FermiC(vi[0])
    for v in vi[1:]: op = op * FermiC(v)
    for o in reversed(oc): op = op * FermiA(o)
    opd = FermiC(oc[0])
    for o in oc[1:]: opd = opd * FermiC(o)
    for v in reversed(vi): opd = opd * FermiA(v)
    return jordan_wigner(op - opd).sparse_matrix(wire_order=range(nq)).tocsr().astype(complex)

def eg(thetas, Alist):
    psis = [psi_hf.copy()]
    for th, Ak in zip(thetas, Alist): psis.append(expm_multiply(th * Ak, psis[-1]))
    phi = psis[-1]; E = float(np.real(np.vdot(phi, Hs @ phi)))
    c = Hs @ phi; a = phi; grad = np.zeros(len(thetas))
    for k in range(len(thetas) - 1, -1, -1):
        grad[k] = 2.0 * np.real(np.vdot(c, Alist[k] @ a))
        a = expm_multiply(-thetas[k] * Alist[k], a); c = expm_multiply(-thetas[k] * Alist[k], c)
    return E, grad

def build_state(thetas, Alist):
    phi = psi_hf.copy()
    for th, Ak in zip(thetas, Alist): phi = expm_multiply(th * Ak, phi)
    return phi

def optimize(Alist, x0):
    r = minimize(lambda x: eg(x, Alist)[0], x0, jac=lambda x: eg(x, Alist)[1],
                 method="L-BFGS-B", options={"maxiter": 1500, "ftol": 1e-13, "gtol": 1e-9})
    return r.x, float(r.fun)

def screen(state, order, keep):
    cand = []
    for oc in itertools.combinations(occ, order):
        for vi in itertools.combinations(virt, order):
            G = genk(oc, vi)
            g = abs(np.vdot(state, Hs @ (G @ state)) - np.vdot(state, G @ (Hs @ state)))
            cand.append((g, G))
    cand.sort(key=lambda t: -t[0])
    return [G for _, G in cand[:keep]], len(cand)

# S+D
th, E = optimize(A, np.zeros(len(A)))
print(f"S+D: err={abs(E-fci)*1000:.3f} mHa", flush=True)
# +triples
t = time.time(); Gt, ntot = screen(build_state(th, A), 3, NT)
A = A + Gt; th, E = optimize(A, np.concatenate([th, np.zeros(len(Gt))]))
print(f"S+D+{NT}T (of {ntot}): err={abs(E-fci)*1000:.3f} mHa ({time.time()-t:.0f}s)", flush=True)
# +quadruples
t = time.time(); Gq, qtot = screen(build_state(th, A), 4, NQ)
A = A + Gq; th, E = optimize(A, np.concatenate([th, np.zeros(len(Gq))]))
errq = abs(E - fci) * 1000
print(f"S+D+{NT}T+{NQ}Q (of {qtot}): err={errq:.3f} mHa chem={errq<=CHEM} ({time.time()-t:.0f}s)", flush=True)
print(json.dumps({"mol": MOL, "sdt_triples": NT, "quads": NQ, "quad_total": qtot,
                  "final_err_mHa": round(errq, 3), "chem_acc": bool(errq <= CHEM)}), flush=True)
