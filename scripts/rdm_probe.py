#!/usr/bin/env python3
"""Decisive probe for the 2-RDM idea: does the TRUE two-particle information rank
operators better than the bare coupling |h_pqrs|?

For each double excitation i,j->a,b we score it by the magnitude of the amplitude of the
corresponding doubly-excited determinant in the exact ground state,
   |c_ijab| = |<Phi_ij^ab | psi_FCI>|,
which is exactly the information a DMRG/FCI 2-RDM encodes (the FCI value is the ceiling;
CISD/DMRG at finite bond dimension are cheaper approximations to it). We rank the pool by
|c_ijab|, run the SAME incremental construction, and compare operators-to-chemical-accuracy
against the coupling readout and the ADAPT gradient.

NOTE (honesty): obtaining c_ijab requires (near-)solving the active space classically; this
probe measures the information CEILING / the value of a classical 2-RDM warm-start, not a
zero-cost improvement.
"""
import sys, json, argparse, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("scripts", "src", "src/model"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane import numpy as pnp
from scipy.sparse.linalg import eigsh
import adapt_compare as ac
import mol_db

def fci_vec(mol):
    H, nq = mol_db.build_hamiltonian(mol)
    mat = H.sparse_matrix(wire_order=range(nq)).tocsr()
    val, vec = eigsh(mat, k=1, which="SA", tol=1e-9, maxiter=20000)
    return np.asarray(vec[:, 0]), nq

def amp_order(mol):
    H, nq, fci, hf, pool, energy = ac.setup(mol)
    v, _ = fci_vec(mol)
    hf = np.asarray(hf, int)
    def idx(bits):                       # wire 0 = most significant (qml convention)
        return int("".join(str(b) for b in bits), 2)
    sc = []
    for (t, w) in pool:
        if t != "D":
            sc.append(-1.0); continue
        b = hf.copy()
        for x in w:                      # flip occupancy of each involved spin-orbital
            b[x] ^= 1
        sc.append(abs(v[idx(b)]))
    return list(np.argsort(sc)[::-1])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mols", required=True)
    ap.add_argument("--max_ops", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = []
    for mol in a.mols.split(","):
        t0 = time.time()
        order = amp_order(mol)
        r = ac.run(mol, "policy", policy_order=order, max_ops=a.max_ops)
        r["mode"] = "fci_amp"; r["t"] = round(time.time() - t0, 1)
        res.append(r)
        print(f"{mol:18s} fci_amp ops={r['n_ops']:3d} err={r['err_mHa']:6.3f} chem={r['chem']} ({r['t']}s)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    ch = [r["n_ops"] for r in res if r["chem"]]
    import statistics as st
    print(f"\nfci_amp: chem {len(ch)}/{len(res)}  mean_ops={st.mean(ch):.2f}" if ch else "none", flush=True)
    print("wrote", a.out)
