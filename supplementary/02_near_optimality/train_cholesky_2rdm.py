#!/usr/bin/env python3
"""Cholesky-PSD 2-RDM regressor (v3). Predict the particle-particle 2-RDM M (66x66) for a
(6,6) molecule from per-pair physical features + graph pair-pair coupling, with PSD enforced
by construction (M = L Lt, L lower-triangular with positive diagonal -> 2-positivity / N-
representability D-condition). Loss = relative Frobenius ||M_pred - M_true||_F / ||M_true||_F.
Then use the predicted off-diagonal block Gamma_ijab = M[(i,j),(a,b)] to rank operators and
measure operators-to-chemical-accuracy on HELD-OUT molecules vs the coupling readout and the
exact-2-RDM ceiling.
"""
import sys, json, copy, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("scripts", "src", "src/model"):
    sys.path.insert(0, str(ROOT / p))
import adapt_compare as A
import mol_db
B = ROOT / "outputs/phase1_20260531_085133"

dat = np.load(B / "rdm2_data_66.npz", allow_pickle=True)
mols = list(dat["mols"]); M = dat["M"]; X = dat["x"]; C = dat["C"]; HF = dat["hf"]; PAIRS = [tuple(p) for p in dat["pairs"]]
PIDX = {pq: k for k, pq in enumerate(PAIRS)}; NP = len(PAIRS); F = X.shape[2]
print(f"loaded {len(mols)} molecules; pairs={NP}, feat={F}", flush=True)

# reproduce the held-out split used elsewhere (seed-0 shuffle of traj molecule order)
traj = json.load(open(B / "traj_66_full.json"))
order_mols = [d["mol"] for d in traj]
for i in range(10):
    f = B / f"traj_88_{i}.json"
    if f.exists(): order_mols += [d["mol"] for d in json.load(open(f))]
np.random.default_rng(0).shuffle(order_mols)
valset = set(m for m in order_mols[:20] if m.endswith("_66"))
tr = [i for i, m in enumerate(mols) if m not in valset]
va = [i for i, m in enumerate(mols) if m in valset]
print(f"train={len(tr)} val={len(va)} (held-out (6,6): {sorted(mols[i] for i in va)})", flush=True)

class SAB(nn.Module):
    def __init__(self, d, h=4):
        super().__init__(); self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)); self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
    def forward(self, x):
        a, _ = self.att(x, x, x); x = self.n1(x + a); return self.n2(x + self.ff(x))

class Chol2RDM(nn.Module):
    def __init__(self, f=F, d=64):
        super().__init__()
        self.proj = nn.Linear(f, d); self.blocks = nn.ModuleList([SAB(d), SAB(d)])
        self.gen = nn.Sequential(nn.Linear(2 * d + 1, d), nn.ReLU(), nn.Linear(d, 1))
        self.tril = torch.tril_indices(NP, NP)
    def forward(self, x, c):
        e = self.proj(x).unsqueeze(0)
        for b in self.blocks: e = b(e)
        e = e[0]
        ii, jj = self.tril
        feat = torch.cat([e[ii], e[jj], c[ii, jj].unsqueeze(-1)], -1)
        vals = self.gen(feat).squeeze(-1)
        L = torch.zeros(NP, NP)
        L[ii, jj] = vals
        d = torch.arange(NP)
        L[d, d] = Fn.softplus(L[d, d])          # positive diagonal -> PSD, full rank
        Mp = L @ L.T
        # N-representability: fix the particle-pair trace Tr(M)=N(N-1)/2 (=15 for (6,6))
        return Mp * (15.0 / (torch.trace(Mp) + 1e-9))

def t(a): return torch.tensor(a, dtype=torch.float32)
torch.manual_seed(0)
m = Chol2RDM(); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)

def rel_fro(idxs, train=False):
    tot = 0.0
    for i in idxs:
        Mp = m(t(X[i]), t(C[i]))
        Mt = t(M[i])
        loss = torch.norm(Mp - Mt) / (torch.norm(Mt) + 1e-9)
        if train:
            opt.zero_grad(); loss.backward(); opt.step()
        tot += float(loss)
    return tot / len(idxs)

best, bstate = 1e9, None
for ep in range(200):
    m.train(); np.random.shuffle(tr); tl = rel_fro(tr, train=True)
    m.eval()
    with torch.no_grad(): vl = rel_fro(va)
    if vl < best: best, bstate = vl, copy.deepcopy(m.state_dict())
    if ep % 20 == 0 or ep == 199:
        print(f"ep {ep:3d}: train_relFro={tl:.3f}  VAL_relFro={vl:.3f}", flush=True)
print(f"BEST val rel-Frobenius={best:.3f}", flush=True)
m.load_state_dict(bstate); m.eval()
torch.save({"state": bstate}, B / "cholesky_2rdm.pt")

# ---- operator-count eval on held-out molecules ----
def pred_order(mol, Mp, hf):
    H, nq, fci, hf2, pool, energy = A.setup(mol)
    hf = np.asarray(hf, int); sc = []
    for (typ, w) in pool:
        if typ != "D": sc.append(-1.0); continue
        o = tuple(sorted(x for x in w if hf[x] == 1)); v = tuple(sorted(x for x in w if hf[x] == 0))
        if len(o) == 2 and len(v) == 2 and o in PIDX and v in PIDX:
            sc.append(abs(Mp[PIDX[o], PIDX[v]]))
        else: sc.append(-1.0)
    return list(np.argsort(sc)[::-1])

import statistics as st
print("\n=== held-out operator-count eval ===", flush=True)
rows = []
for i in va:
    mol = mols[i]
    with torch.no_grad(): Mp = m(t(X[i]), t(C[i])).numpy()
    rp = A.run(mol, "policy", policy_order=pred_order(mol, Mp, HF[i]), max_ops=50)
    rt = A.run(mol, "policy", policy_order=pred_order(mol, M[i], HF[i]), max_ops=50)   # exact-2RDM ceiling
    rc = A.run(mol, "graph", max_ops=50)                                               # coupling
    rows.append((mol, rp["n_ops"], rp["chem"], rt["n_ops"], rt["chem"], rc["n_ops"], rc["chem"]))
    print(f"{mol:18s} pred={rp['n_ops']:2d}({rp['chem']}) exactM={rt['n_ops']:2d}({rt['chem']}) coupling={rc['n_ops']:2d}({rc['chem']})", flush=True)
def mean(j, ck):
    o = [r[j] for r in rows if r[ck]]; return (len(o), st.mean(o)) if o else (0, 0)
print(f"\nHELD-OUT (6,6) mean ops:  pred-2RDM {mean(1,2)}  |  exact-2RDM {mean(3,4)}  |  coupling {mean(5,6)}", flush=True)
json.dump([dict(mol=r[0], pred=r[1], exact=r[3], coupling=r[5]) for r in rows], open(B / "cholesky_eval_66.json", "w"), indent=1)
print("DONE", flush=True)
