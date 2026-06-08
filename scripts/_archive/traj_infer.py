#!/usr/bin/env python3
"""Run the trained contextual trajectory model autoregressively on a target molecule:
at each step it scores remaining double-excitation operators from their features + the
context (selected operators and their current amplitudes), picks the top one (zero
quantum cost), adds it, and re-optimizes the amplitudes (lightning/adjoint). Logs the
error-vs-operator curve to compare against the static coupling readout's bar.
Usage: python traj_infer.py <MOL_KEY or MOL@1010> <max_ops>"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import adapt_compare as A
import gym_env_adapt as ge
import mol_db

arg = sys.argv[1]; MAXOPS = int(sys.argv[2]) if len(sys.argv) > 2 else 130
if arg.endswith("@1010"):
    base = arg[:-5]; b = mol_db.MOL_DB[base]
    key = f"{base}_t1010"; mol_db.MOL_DB[key] = {"symbols": b["symbols"], "coords": b["coords"], "ae": 10, "ao": 10}
    tag = base
else:
    key = arg; tag = arg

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

H, nq, fci, hf, pool, energy = A.setup(key)
ae = mol_db.MOL_DB[key]["ae"]
occ, vir = ge.hf_occ_virt_sets(ae, nq)
bk = ge.collect_double_candidates_with_coeff(H, occ, vir)
coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
zc = ge.h_stats_and_adjacency_from_H(H, nq); z_w = np.asarray(zc[0], float); cw = np.asarray(zc[1], float)
didx = [i for i, (t, w) in enumerate(pool) if t == "D"]
def feat(i):
    t, w = pool[i]
    cs = coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
    return np.array([cs] + [z_w[k] for k in w] + [cw[k] for k in w], float)
pf = {i: feat(i) for i in didx}
print(f"{tag} (10,10): nq={nq} FCI={fci:.6f} doubles={len(didx)} max_ops={MAXOPS}", flush=True)

sel, theta, curve = [], [], []
t0 = time.time()
for step in range(MAXOPS):
    remaining = [i for i in didx if i not in sel]
    if not remaining:
        break
    cf = torch.tensor(np.stack([(pf[i] - mu) / sd for i in remaining]), dtype=torch.float32)
    if sel:
        hist = torch.tensor(np.stack([np.concatenate([(pf[sel[j]] - mu) / sd, [theta[j]]]) for j in range(len(sel))]), dtype=torch.float32)
    else:
        hist = torch.zeros((0, 10), dtype=torch.float32)
    with torch.no_grad():
        nxt = remaining[int(m(cf, hist).argmax())]
    sel.append(nxt)
    theta, E, fc = A.opt(energy, [pool[i] for i in sel], list(theta) + [0.0])
    err = abs(E - fci) * 1000
    curve.append([len(sel), round(err, 4)])
    print(f"  ops={len(sel):3d} err={err:8.3f} mHa chem={err<=1.6} ({time.time()-t0:.0f}s)", flush=True)
    Path(ROOT / f"outputs/phase1_20260531_085133/curve_{tag}_traj_1010.json").write_text(
        json.dumps({"mol": tag, "mode": "trajectory-model", "nq": nq, "fci": fci, "curve": curve, "chem": bool(err <= 1.6)}))
    if err <= 1.6:
        break
print(f"DONE {tag} trajectory-model: ops={len(sel)} err={err:.3f} chem={err<=1.6}", flush=True)
