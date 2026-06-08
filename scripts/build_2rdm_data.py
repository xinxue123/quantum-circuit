#!/usr/bin/env python3
"""Build ground-truth particle-particle 2-RDM dataset for (6,6) molecules (12 spin-orbitals,
66 pairs). For each molecule: M[P,Q]=<phi_P|phi_Q> (PSD Gram), per-pair physical features x[P],
graph pair-pair coupling C[P,Q], and HF occupations. Saved to one npz for the Cholesky trainer."""
import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("scripts", "src", "src/model"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from scipy.sparse.linalg import eigsh
from pyscf import gto, scf
import adapt_compare as A
import gym_env_adapt as ge
import mol_db
B = ROOT / "outputs/phase1_20260531_085133"

NQ = 12
PAIRS = [(p, q) for p in range(NQ) for q in range(p + 1, NQ)]      # 66
PIDX = {pq: k for k, pq in enumerate(PAIRS)}
NP = len(PAIRS)
POP = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)

def sign_arrays(nq, dim):
    idx = np.arange(dim)
    sgn = []
    for r in range(nq):
        mask = 0
        for k in range(r):
            mask |= (1 << (nq - 1 - k))
        sgn.append(1 - 2 * (POP[idx & mask] & 1))
    return idx, sgn

def annihilate(v, r, nq, idx, sgn):
    bit_r = 1 << (nq - 1 - r)
    occ = (idx & bit_r) != 0
    out = np.zeros_like(v)
    src = idx[occ]
    out[src ^ bit_r] = sgn[r][occ] * v[src]
    return out

def eps_so(mol, ae, ao):
    e = mol_db.MOL_DB[mol]
    m = gto.M(atom=[[s, tuple(float(x) for x in c)] for s, c in zip(e["symbols"], e["coords"])],
              basis="sto-3g", unit="Angstrom", verbose=0)
    mf = scf.RHF(m); mf.kernel(); nc = (m.nelectron - ae) // 2
    return np.repeat(np.asarray(mf.mo_energy)[nc:nc + ao], 2)

def build(mol):
    H, nq, fci, hf, pool, energy = A.setup(mol)
    if nq != NQ: return None
    mat = H.sparse_matrix(wire_order=range(nq)).tocsr()
    _, vec = eigsh(mat, k=1, which="SA", tol=1e-9, maxiter=20000)
    v0 = np.asarray(vec[:, 0])
    ph = v0[np.argmax(np.abs(v0))]; v0 = v0 * np.conj(ph) / abs(ph)   # fix global phase
    v = v0.real; v = v / np.linalg.norm(v)                            # real, normalized
    idx, sgn = sign_arrays(nq, v.size)
    Phi = np.zeros((NP, v.size))
    for k, (p, q) in enumerate(PAIRS):
        Phi[k] = annihilate(annihilate(v, p, nq, idx, sgn), q, nq, idx, sgn)   # a_q a_p |v>
    M = Phi @ Phi.T                                                            # PSD Gram, 66x66
    eps = eps_so(mol, mol_db.MOL_DB[mol]["ae"], mol_db.MOL_DB[mol]["ao"]); emax = np.abs(eps).max() + 1e-12
    z_w, corr_w, Adj = ge.h_stats_and_adjacency_from_H(H, nq)
    Adj = np.asarray(Adj, float); amax = Adj.max() + 1e-12
    hf = np.asarray(hf, int)
    x = np.zeros((NP, 7))
    Crow = np.zeros(NP)
    Cmat = np.zeros((NP, NP))
    for a, (p, q) in enumerate(PAIRS):
        for b, (r, s) in enumerate(PAIRS):
            Cmat[a, b] = (Adj[p, r] + Adj[p, s] + Adj[q, r] + Adj[q, s]) / amax
    for a, (p, q) in enumerate(PAIRS):
        to = hf[p] + hf[q]   # 2=occ-occ, 1=occ-virt, 0=virt-virt
        x[a] = [(eps[p] + eps[q]) / emax, eps[p] * eps[q] / emax**2, abs(eps[p] - eps[q]) / emax,
                float(to == 2), float(to == 1), float(to == 0), Cmat[a].sum() / NP]
    return dict(mol=mol, M=M.astype(np.float32), x=x.astype(np.float32),
                C=Cmat.astype(np.float32), hf=hf.astype(np.int8))

if __name__ == "__main__":
    mols = [m for m in sys.argv[1].split(",") if mol_db.MOLECULE_INFO.get(m) == (6, 6)]
    print(f"{len(mols)} genuine (6,6) molecules", flush=True)
    data = {}
    t0 = time.time()
    for i, mol in enumerate(mols):
        try:
            d = build(mol)
        except Exception as ex:
            print("skip", mol, ex, flush=True); continue
        if d is None: continue
        data[mol] = d
        if i % 10 == 0:
            print(f"[{i}/{len(mols)}] {mol} ok ({time.time()-t0:.0f}s)", flush=True)
    mols_ok = list(data)
    np.savez_compressed(B / "rdm2_data_66.npz",
                        mols=np.array(mols_ok),
                        M=np.stack([data[m]["M"] for m in mols_ok]),
                        x=np.stack([data[m]["x"] for m in mols_ok]),
                        C=np.stack([data[m]["C"] for m in mols_ok]),
                        hf=np.stack([data[m]["hf"] for m in mols_ok]),
                        pairs=np.array(PAIRS))
    print(f"saved rdm2_data_66.npz : {len(mols_ok)} molecules ({time.time()-t0:.0f}s) ; DONE", flush=True)
