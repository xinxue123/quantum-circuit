#!/usr/bin/env python3
"""Test whether coupling + residual can represent the gradient ONCE the residual is given
the two-body correlations the gradient actually depends on. Augment per-operator features
with the 6 pairwise <Z_k Z_l> among the operator's 4 orbitals (read once per step from the
current state) -- the dynamic couple-edge features of the original heterogeneous graph.
Retrain on the existing 140-molecule trajectories (no new ADAPT, no VQE). Report val top-1
vs the coupling baseline and the previous occupation-only residual."""
import sys, json, copy
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane import numpy as pnp
import adapt_compare as A
import gym_env_adapt as ge
import mol_db
B = ROOT / "outputs/phase1_20260531_085133"

traj = json.load(open(B / "traj_66_full.json"))
for i in range(10):
    f = B / f"traj_88_{i}.json"
    if f.exists(): traj += json.load(open(f))
print(f"dataset: {len(traj)} molecules, {sum(len(d['seq']) for d in traj)} steps", flush=True)

def setup_feats(key):
    H, nq, fci, hf, pool, energy = A.setup(key)
    ae = mol_db.MOL_DB[key]["ae"]
    occ_set, vir_set = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    didx = [i for i, (t, w) in enumerate(pool) if t == "D"]
    info = {}
    for i in didx:
        w = pool[i][1]; c = coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
        info[i] = dict(w=tuple(w), c=abs(c), og=frozenset(x for x in w if hf[x] == 1), vg=frozenset(x for x in w if hf[x] == 0))
    cmax = max([info[i]["c"] for i in didx], default=1.0) + 1e-12
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev)
    def zq(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        singles = [qml.expval(qml.PauliZ(k)) for k in range(nq)]
        pairs = [qml.expval(qml.PauliZ(k) @ qml.PauliZ(l)) for k in range(nq) for l in range(k + 1, nq)]
        return singles + pairs
    pair_index = {}
    idx = nq
    for k in range(nq):
        for l in range(k + 1, nq):
            pair_index[(k, l)] = idx; idx += 1
    return dict(nq=nq, hf=hf, pool=pool, didx=didx, info=info, cmax=cmax, zq=zq, pidx=pair_index)

def zz(g, vals, k, l):
    a, b = (k, l) if k < l else (l, k)
    return vals[g["pidx"][(a, b)]]

def cand_features(S, g, vals):
    info = g["info"]; npool = len(g["didx"]); nq = g["nq"]
    n = [(1.0 - vals[k]) / 2.0 for k in range(nq)]
    sel_og = [info[s]["og"] for s in S]; sel_vg = [info[s]["vg"] for s in S]
    cand = [i for i in g["didx"] if i not in S]; feats = []; base = []
    for i in cand:
        di = info[i]; w = di["w"]; og, vg = di["og"], di["vg"]
        oo_list = sorted(og); vv_list = sorted(vg)
        if len(oo_list) != 2 or len(vv_list) != 2:
            continue
        ii, jj = oo_list; aa, bb = vv_list
        avail = max(n[ii], 0) * max(n[jj], 0) * max(1 - n[aa], 0) * max(1 - n[bb], 0)
        # 6 pairwise correlations among the operator's 4 orbitals (two-body state info)
        z6 = [zz(g, vals, ii, jj), zz(g, vals, aa, bb), zz(g, vals, ii, aa),
              zz(g, vals, ii, bb), zz(g, vals, jj, aa), zz(g, vals, jj, bb)]
        if S:
            oo = sum(1 for s in sel_og if s & og) / len(S); ov = sum(1 for s in sel_vg if s & vg) / len(S)
            oa = sum(1 for k in range(len(S)) if (sel_og[k] | sel_vg[k]) & (og | vg)) / len(S)
        else: oo = ov = oa = 0.0
        feats.append([di["c"] / g["cmax"], avail] + z6 + [oo, ov, oa, len(S) / npool])
        base.append(di["c"] / g["cmax"])
    return cand, np.array(feats, float), np.array(base, float)

FDIM = 12
class Residual(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FDIM, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, feat, base):
        return base + self.net(feat).squeeze(-1)

G = {}
def gg(k):
    if k not in G: G[k] = setup_feats(k)
    return G[k]
def examples(keys):
    ex = []
    for d in traj:
        if d["mol"] not in keys: continue
        try: g = gg(d["mol"])
        except Exception: continue
        S = []
        for k, step in enumerate(d["seq"]):
            if step["idx"] not in g["info"]: S.append(step["idx"]); continue
            if k == 0:
                vals = np.array(g["zq"](pnp.array([]), []), float)
            else:
                vals = np.array(g["zq"](pnp.array(d["seq"][k-1]["theta"]), [g["pool"][s] for s in S]), float)
            cand, feat, base = cand_features(S, g, vals)
            if step["idx"] in cand: ex.append((feat, base, cand.index(step["idx"])))
            S.append(step["idx"])
    return ex
mols = [d["mol"] for d in traj]; rng = np.random.default_rng(0); rng.shuffle(mols)
vk = set(mols[:20]); tk = set(mols[20:])
TR = examples(tk); VA = examples(vk)
print(f"train ex={len(TR)} | val ex={len(VA)}  (FDIM={FDIM}, with 2-body <ZZ>)", flush=True)
def base_acc(ex): return sum(int(np.argmax(b) == l) for _, b, l in ex) / max(len(ex), 1)
print(f"coupling-only val top1={base_acc(VA):.3f} (prev occupation-only residual best val~0.48)", flush=True)
torch.manual_seed(0); m = Residual(); opt = torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=5e-4); lf = nn.CrossEntropyLoss()
def acc(ex):
    m.eval(); c = 0
    with torch.no_grad():
        for feat, base, lab in ex:
            if int(m(torch.tensor(feat, dtype=torch.float32), torch.tensor(base, dtype=torch.float32)).argmax()) == lab: c += 1
    return c / max(len(ex), 1)
best, bep = -1, 0
for ep in range(250):
    m.train(); np.random.shuffle(TR); opt.zero_grad(); tot = 0.0
    for feat, base, lab in TR:
        loss = lf(m(torch.tensor(feat, dtype=torch.float32), torch.tensor(base, dtype=torch.float32)).unsqueeze(0), torch.tensor([lab])); loss.backward(); tot += float(loss)
    opt.step(); va = acc(VA)
    if va > best: best, bep = va, ep
    if ep % 25 == 0 or ep == 249: print(f"ep {ep}: loss={tot/len(TR):.4f} train={acc(TR):.3f} VAL={va:.3f}", flush=True)
print(f"BEST val={best:.3f} at ep {bep} | coupling-only val={base_acc(VA):.3f}", flush=True)
print("DONE retrain_2body", flush=True)
