#!/usr/bin/env python3
"""Off-diagonal test: give the residual the 1-RDM OFF-DIAGONAL coherences
<a_v^dag a_o + h.c.> connecting the operator's occupied and virtual orbitals (the
single-excitation transition amplitudes) -- genuinely off-diagonal but one-body, hence
O(n^2) per step (shared across candidates), cheaper than the per-candidate 2-RDM. Does
this let coupling+residual beat the coupling baseline? Retrain on existing trajectories."""
import sys, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane import numpy as pnp
from pennylane.fermi import FermiC, FermiA, jordan_wigner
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
    occ_set, vir_set = ge.hf_occ_virt_sets(ae, nq); occ = sorted(occ_set); vir = sorted(vir_set)
    bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    didx = [i for i, (t, w) in enumerate(pool) if t == "D"]
    info = {}
    for i in didx:
        w = pool[i][1]
        info[i] = dict(w=tuple(w), c=abs(coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))),
                       og=frozenset(x for x in w if hf[x] == 1), vg=frozenset(x for x in w if hf[x] == 0))
    cmax = max([info[i]["c"] for i in didx], default=1.0) + 1e-12
    ov_pairs = [(o, v) for o in occ for v in vir]
    obs = [jordan_wigner(FermiC(v) * FermiA(o) + FermiC(o) * FermiA(v)) for (o, v) in ov_pairs]
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev)
    def zq(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        return [qml.expval(qml.PauliZ(k)) for k in range(nq)] + [qml.expval(o) for o in obs]
    return dict(nq=nq, hf=hf, pool=pool, didx=didx, info=info, cmax=cmax, zq=zq,
                ovidx={pr: nq + i for i, pr in enumerate(ov_pairs)})

def cand_features(S, g, vals):
    info = g["info"]; npool = len(g["didx"]); nq = g["nq"]
    n = [(1.0 - vals[k]) / 2.0 for k in range(nq)]
    def coh(o, v): return abs(vals[g["ovidx"][(o, v)]])
    sel_og = [info[s]["og"] for s in S]; sel_vg = [info[s]["vg"] for s in S]
    cand = [i for i in g["didx"] if i not in S]; feats = []; base = []
    for i in cand:
        di = info[i]; og, vg = di["og"], di["vg"]
        oo_l = sorted(og); vv_l = sorted(vg)
        if len(oo_l) != 2 or len(vv_l) != 2: continue
        ii, jj = oo_l; aa, bb = vv_l
        avail = max(n[ii], 0) * max(n[jj], 0) * max(1 - n[aa], 0) * max(1 - n[bb], 0)
        c4 = [coh(ii, aa), coh(ii, bb), coh(jj, aa), coh(jj, bb)]   # off-diagonal 1-RDM coherences
        if S:
            oo = sum(1 for s in sel_og if s & og) / len(S); ov = sum(1 for s in sel_vg if s & vg) / len(S)
            oa = sum(1 for k in range(len(S)) if (sel_og[k] | sel_vg[k]) & (og | vg)) / len(S)
        else: oo = ov = oa = 0.0
        feats.append([di["c"] / g["cmax"], avail] + c4 + [oo, ov, oa, len(S) / npool])
        base.append(di["c"] / g["cmax"])
    return cand, np.array(feats, float), np.array(base, float)

FDIM = 10
class Residual(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FDIM, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, feat, base): return base + self.net(feat).squeeze(-1)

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
            vals = np.array(g["zq"](pnp.array(d["seq"][k-1]["theta"] if k > 0 else []), [g["pool"][s] for s in S]), float)
            cand, feat, base = cand_features(S, g, vals)
            if step["idx"] in cand: ex.append((feat, base, cand.index(step["idx"])))
            S.append(step["idx"])
    return ex
mols = [d["mol"] for d in traj]; rng = np.random.default_rng(0); rng.shuffle(mols)
vk = set(mols[:20]); tk = set(mols[20:])
TR = examples(tk); VA = examples(vk)
def base_acc(ex): return sum(int(np.argmax(b) == l) for _, b, l in ex) / max(len(ex), 1)
print(f"train ex={len(TR)} val ex={len(VA)} | coupling-only val={base_acc(VA):.3f} (off-diagonal 1-RDM features)", flush=True)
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
print("DONE retrain_offdiag", flush=True)
