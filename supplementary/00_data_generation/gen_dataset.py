#!/usr/bin/env python3
"""Generate supervised training data for a learned operator-importance readout of
the heterogeneous graph. Per double-excitation operator, features are exactly the
graph-encoded quantities (coupling magnitude + the 4 involved orbitals' z/corr
weights); the label is the one-shot ADAPT gradient |<[H,A]>| at HF (scale-agnostic
operator importance). Saved per-molecule for ranking-loss training."""
import sys, json, argparse, pickle
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"src/model")); sys.path.insert(0, str(ROOT/"scripts"))
import pennylane as qml
from pennylane import numpy as pnp
import gym_env_adapt as ge
import mol_db
import adapt_compare as A

def feats_labels(mol):
    H, nq, fci, hf, pool, energy = A.setup(mol)
    ae = mol_db.MOL_DB[mol]["ae"]
    occ, virt = ge.hf_occ_virt_sets(ae, nq)
    buckets = ge.collect_double_candidates_with_coeff(H, occ, virt)
    coup = {}
    for info in buckets.values():
        coup[tuple(info["wires"])] = float(info.get("coeff_sum", 0.0))
    zc = ge.h_stats_and_adjacency_from_H(H, nq)
    z_w = np.asarray(zc[0], dtype=float); corr_w = np.asarray(zc[1], dtype=float)
    feats, labels = [], []
    for (t, w) in pool:
        if t != "D":
            continue
        cs = coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
        f = [cs] + [z_w[k] for k in w] + [corr_w[k] for k in w]  # 9 features
        g = float(np.array(qml.grad(energy)(pnp.array([0.0], requires_grad=True), [(t, w)]), dtype=float)[0])
        feats.append(f); labels.append(abs(g))
    return np.array(feats, dtype=float), np.array(labels, dtype=float)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecules", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = []
    for mol in a.molecules.split(","):
        mol = mol.strip()
        if not mol: continue
        try:
            X, y = feats_labels(mol)
            if len(y) >= 3:
                data.append({"mol": mol, "X": X, "y": y})
                print(f"{mol}: {len(y)} ops, label range [{y.min():.4f},{y.max():.4f}]", flush=True)
        except Exception as e:
            print(f"{mol}: SKIP ({str(e)[:70]})", flush=True)
    with open(a.out, "wb") as f:
        pickle.dump(data, f)
    print(f"saved {len(data)} molecules -> {a.out}")
