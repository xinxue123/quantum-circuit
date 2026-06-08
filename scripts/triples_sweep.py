#!/usr/bin/env python3
"""Sweep the number of triples K for joint S+D+T UCC on stretched H6.
Reuses one screening pass; reports how error decays with K (and full UCCSDT)."""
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
KLIST = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["12", "40", "80", "200", "400"])]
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
A_sd = [sd_A("S", w) for w in singles] + [sd_A("D", w) for w in doubles]
nsd = len(A_sd)
print(f"{MOL}: nq={nq} FCI={fci:.5f} #S+D={nsd}", flush=True)

def make_eg(A):
    def eg(thetas):
        psis = [psi_hf.copy()]
        for th, Ak in zip(thetas, A): psis.append(expm_multiply(th * Ak, psis[-1]))
        phi = psis[-1]; E = float(np.real(np.vdot(phi, Hs @ phi)))
        c = Hs @ phi; a = phi; grad = np.zeros(len(thetas))
        for k in range(len(thetas) - 1, -1, -1):
            grad[k] = 2.0 * np.real(np.vdot(c, A[k] @ a))
            a = expm_multiply(-thetas[k] * A[k], a); c = expm_multiply(-thetas[k] * A[k], c)
        return E, grad
    return eg
eg_sd = make_eg(A_sd)
res = minimize(lambda x: eg_sd(x)[0], np.zeros(nsd), jac=lambda x: eg_sd(x)[1],
               method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-9})
theta_sd = res.x; E_sd = float(res.fun); psi_sd = expm_multiply if False else None
# build psi_sd
phi = psi_hf.copy()
for th, Ak in zip(theta_sd, A_sd): phi = expm_multiply(th * Ak, phi)
psi_sd = phi
print(f"S+D ceiling: err={abs(E_sd-fci)*1000:.3f} mHa", flush=True)
def Gtrip(oc, vi):
    i, j, k = oc; aa, bb, cc = vi
    T = FermiC(aa)*FermiC(bb)*FermiC(cc)*FermiA(k)*FermiA(j)*FermiA(i)
    Td = FermiC(i)*FermiC(j)*FermiC(k)*FermiA(cc)*FermiA(bb)*FermiA(aa)
    return jordan_wigner(T - Td).sparse_matrix(wire_order=range(nq)).tocsr().astype(complex)
cand = []
for oc in itertools.combinations(occ, 3):
    for vi in itertools.combinations(virt, 3):
        G = Gtrip(oc, vi)
        grad = abs(np.vdot(psi_sd, Hs @ (G @ psi_sd)) - np.vdot(psi_sd, G @ (Hs @ psi_sd)))
        cand.append((grad, G))
cand.sort(key=lambda t: -t[0])
print(f"triples screened={len(cand)}", flush=True)
out = {"mol": MOL, "sd_err_mHa": round(abs(E_sd-fci)*1000, 3), "sweep": []}
for K in KLIST:
    K = min(K, len(cand))
    A = A_sd + [G for _, G in cand[:K]]
    eg = make_eg(A); t = time.time()
    r = minimize(lambda x: eg(x)[0], np.concatenate([theta_sd, np.zeros(K)]),
                 jac=lambda x: eg(x)[1], method="L-BFGS-B",
                 options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-9})
    err = abs(float(r.fun) - fci) * 1000
    print(f"  S+D+{K}T: err={err:.3f} mHa chem={err<=CHEM} ({time.time()-t:.0f}s)", flush=True)
    out["sweep"].append({"K": K, "err_mHa": round(err, 3), "chem": bool(err <= CHEM)})
print(json.dumps(out), flush=True)
