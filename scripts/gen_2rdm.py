#!/usr/bin/env python3
"""Step A (de-risk): build the ground-truth particle-particle 2-RDM as a Gram matrix
   M[(p,q),(r,s)] = <psi| a_p^dag a_q^dag a_s a_r |psi> = <phi_pq | phi_rs>,  phi_rs = a_s a_r |psi>,
which is PSD by construction. Its occ-pair x virt-pair block element M[(i,j),(a,b)] = Gamma_ijab
is exactly the off-diagonal 2-RDM that drives operator selection. Validate that ranking double
excitations by |Gamma_ijab| reproduces the ~7.9-operator FCI ceiling.
"""
import sys, json, argparse, time, itertools
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("scripts", "src", "src/model"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from scipy.sparse.linalg import eigsh
import adapt_compare as A
import mol_db

def fci_vec(mol):
    H, nq = mol_db.build_hamiltonian(mol)
    mat = H.sparse_matrix(wire_order=range(nq)).tocsr()
    _, vec = eigsh(mat, k=1, which="SA", tol=1e-9, maxiter=20000)
    return np.asarray(vec[:, 0]), nq

def annihilate(v, r, nq):
    """a_r |v> in the qml computational basis (wire 0 = most significant bit).
    JW sign = (-1)^(number of occupied wires 0..r-1)."""
    out = np.zeros_like(v)
    bit_r = 1 << (nq - 1 - r)
    # higher-significance wires than r are wires 0..r-1
    mask_before = 0
    for k in range(r):
        mask_before |= (1 << (nq - 1 - k))
    idx = np.arange(v.size)
    occ = (idx & bit_r) != 0
    sign = 1 - 2 * (np.array([bin(i & mask_before).count("1") for i in idx]) & 1)
    src = idx[occ]
    out[src ^ bit_r] = sign[occ] * v[src]
    return out

def phi(v, r, s, nq):     # a_s a_r |v>
    return annihilate(annihilate(v, r, nq), s, nq)

def gamma_order(mol):
    H, nq, fci, hf, pool, energy = A.setup(mol)
    v, _ = fci_vec(mol)
    # cache phi for occ pairs and virt pairs that appear in the pool
    cache = {}
    def getphi(a, b):
        key = (a, b)
        if key not in cache: cache[key] = phi(v, a, b, nq)
        return cache[key]
    hf = np.asarray(hf, int)
    sc = []
    for (t, w) in pool:
        if t != "D":
            sc.append(-1.0); continue
        o = [x for x in w if hf[x] == 1]; vv = [x for x in w if hf[x] == 0]
        # Gamma_ijab = <psi| a_i^dag a_j^dag a_b a_a |psi> = <phi_ij | phi_ab>
        g = np.vdot(getphi(o[0], o[1]), getphi(vv[0], vv[1])) if len(o) == 2 and len(vv) == 2 else 0.0
        sc.append(abs(g))
    return list(np.argsort(sc)[::-1])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mols", required=True)
    ap.add_argument("--max_ops", type=int, default=50)
    a = ap.parse_args()
    for mol in a.mols.split(","):
        t0 = time.time()
        order = gamma_order(mol)
        r = A.run(mol, "policy", policy_order=order, max_ops=a.max_ops)
        print(f"{mol:18s} gamma2RDM ops={r['n_ops']:3d} err={r['err_mHa']:6.3f} chem={r['chem']} ({time.time()-t0:.1f}s)", flush=True)
