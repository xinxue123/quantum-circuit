#!/usr/bin/env python3
"""Diagnose why the trajectory model underperforms the raw coupling readout at (10,10):
(1) feature-distribution shift between (6,6) training and (10,10) inference, and
(2) whether the model recovers the coupling ranking at step 0 (empty context)."""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
import gym_env_adapt as ge, mol_db

class TrajModel(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.op = nn.Sequential(nn.Linear(9, d), nn.ReLU(), nn.Linear(d, d))
        self.hist = nn.Sequential(nn.Linear(10, d), nn.ReLU(), nn.Linear(d, d))
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.d = d
    def forward(self, cf, hist):
        e = self.op(cf)
        c = self.hist(hist).mean(0) if hist.shape[0] > 0 else torch.zeros(self.d)
        c = c.unsqueeze(0).expand(e.shape[0], -1)
        return self.score(torch.cat([e, c], -1)).squeeze(-1)

ck = torch.load(ROOT / "outputs/phase1_20260531_085133/traj_model.pt", map_location="cpu", weights_only=False)
m = TrajModel(ck["d"]); m.load_state_dict(ck["state"]); m.eval()
mu, sd = ck["mu"], ck["sd"]

# build C2H6 (10,10) features WITHOUT FCI (fast)
b = mol_db.MOL_DB["C2H6"]
H, nq = qml.qchem.molecular_hamiltonian(b["symbols"], np.array(b["coords"], float),
            active_electrons=10, active_orbitals=10, basis="sto-3g", method="pyscf")
ae = 10
occ, vir = ge.hf_occ_virt_sets(ae, nq)
bk = ge.collect_double_candidates_with_coeff(H, occ, vir)
coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
zc = ge.h_stats_and_adjacency_from_H(H, nq); z_w = np.asarray(zc[0], float); cw = np.asarray(zc[1], float)
s, d = qml.qchem.excitations(ae, nq)
doubles = [tuple(w) for w in d]
F = np.array([[coup.get(w, coup.get(tuple(sorted(w)), 0.0))] + [z_w[k] for k in w] + [cw[k] for k in w] for w in doubles], float)
print(f"C2H6 (10,10): nq={nq}  #doubles={len(doubles)}")

names = ["coupling", "zw1", "zw2", "zw3", "zw4", "cw1", "cw2", "cw3", "cw4"]
print("\n=== FEATURE-DISTRIBUTION SHIFT (train (6,6) mu/sd  vs  (10,10) range) ===")
for j in range(9):
    print(f"  {names[j]:9s} train mu={mu[j]:+.4f} sd={sd[j]:.4f} | (10,10) mean={F[:,j].mean():+.4f} min={F[:,j].min():+.4f} max={F[:,j].max():+.4f}")
Z = (F - mu) / sd
print(f"\n  standardized |z|>3 fraction overall: {(np.abs(Z)>3).mean():.3f}")
print(f"  per-dim |z|>3 fraction: {np.round((np.abs(Z)>3).mean(0),3)}")

print("\n=== STEP-0 RANKING: model (empty context) vs raw coupling ===")
with torch.no_grad():
    sc = m(torch.tensor(Z, dtype=torch.float32), torch.zeros((0, 10), dtype=torch.float32)).numpy()
mtop = np.argsort(-sc)[:10]; ctop = np.argsort(-F[:, 0])[:10]
print(f"  model   top-1 = double {doubles[mtop[0]]}  (its coupling={F[mtop[0],0]:.4f})")
print(f"  coupling top-1 = double {doubles[ctop[0]]}  (coupling={F[ctop[0],0]:.4f}, the max)")
print(f"  model picks the max-coupling operator first? {mtop[0]==ctop[0]}")
print(f"  top-10 overlap (model vs coupling): {len(set(mtop)&set(ctop))}/10")
print(f"  Spearman-ish: model's top-1 coupling rank = {int((np.argsort(-F[:,0])==mtop[0]).argmax())} of {len(doubles)}")
