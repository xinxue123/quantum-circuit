#!/usr/bin/env python3
"""Merge the campaign trajectories ((6,6) + (8,8)) and retrain the RESIDUAL model on the
larger dataset, with a 20-molecule held-out validation split and early stopping. Then run
the cheap (10,10) feasibility gate. score(G)=coupling_norm(G)+r_theta(G|S), r zero-init."""
import sys, json, itertools, copy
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

# ---- merge ----
traj = json.load(open(B / "traj_66_full.json"))
for i in range(10):
    f = B / f"traj_88_{i}.json"
    if f.exists():
        traj += json.load(open(f))
print(f"merged dataset: {len(traj)} molecules, {sum(len(d['seq']) for d in traj)} steps", flush=True)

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
        info[i] = dict(w=w, c=abs(c), og=frozenset(x for x in w if hf[x] == 1), vg=frozenset(x for x in w if hf[x] == 0))
    cmax = max([info[i]["c"] for i in didx], default=1.0) + 1e-12
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev)
    def occq(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        return [qml.expval(qml.PauliZ(k)) for k in range(nq)]
    return dict(nq=nq, fci=fci, hf=hf, pool=pool, didx=didx, info=info, cmax=cmax, occq=occq)

def cand_features(S, g, occ_vec):
    info = g["info"]; npool = len(g["didx"])
    sel_og = [info[s]["og"] for s in S]; sel_vg = [info[s]["vg"] for s in S]
    cand = [i for i in g["didx"] if i not in S]; feats = []; base = []
    for i in cand:
        di = info[i]; og, vg = di["og"], di["vg"]; avail = 1.0
        for x in og: avail *= max(occ_vec[x], 0.0)
        for x in vg: avail *= max(1.0 - occ_vec[x], 0.0)
        if S:
            oo = sum(1 for s in sel_og if s & og) / len(S); ov = sum(1 for s in sel_vg if s & vg) / len(S)
            oa = sum(1 for k in range(len(S)) if (sel_og[k] | sel_vg[k]) & (og | vg)) / len(S)
        else: oo = ov = oa = 0.0
        feats.append([di["c"] / g["cmax"], avail, oo, ov, oa, len(S) / npool]); base.append(di["c"] / g["cmax"])
    return cand, np.array(feats, float), np.array(base, float)

class Residual(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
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
            if k == 0: occ_vec = np.array([1.0 if g["hf"][x] else 0.0 for x in range(g["nq"])])
            else:
                Z = np.array(g["occq"](pnp.array(d["seq"][k-1]["theta"]), [g["pool"][s] for s in S]), float); occ_vec = (1 - Z) / 2
            cand, feat, base = cand_features(S, g, occ_vec)
            if step["idx"] in cand: ex.append((feat, base, cand.index(step["idx"])))
            S.append(step["idx"])
    return ex
mols = [d["mol"] for d in traj]; rng = np.random.default_rng(0); rng.shuffle(mols)
vk = set(mols[:20]); tk = set(mols[20:])
TR = examples(tk); VA = examples(vk)
print(f"train mols={len(tk)} ex={len(TR)} | val mols={len(vk)} ex={len(VA)}", flush=True)
def base_acc(ex): return sum(int(np.argmax(b) == l) for _, b, l in ex) / max(len(ex), 1)
print(f"coupling-only top1: train={base_acc(TR):.3f} val={base_acc(VA):.3f}", flush=True)
torch.manual_seed(0); m = Residual(); opt = torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=1e-3); lf = nn.CrossEntropyLoss()
def acc(ex):
    m.eval(); c = 0
    with torch.no_grad():
        for feat, base, lab in ex:
            if int(m(torch.tensor(feat, dtype=torch.float32), torch.tensor(base, dtype=torch.float32)).argmax()) == lab: c += 1
    return c / max(len(ex), 1)
best, bstate, bep = -1, None, 0
for ep in range(250):
    m.train(); np.random.shuffle(TR); opt.zero_grad(); tot = 0.0
    for feat, base, lab in TR:
        loss = lf(m(torch.tensor(feat, dtype=torch.float32), torch.tensor(base, dtype=torch.float32)).unsqueeze(0), torch.tensor([lab])); loss.backward(); tot += float(loss)
    opt.step(); va = acc(VA)
    if va > best: best, bstate, bep = va, copy.deepcopy(m.state_dict()), ep
    if ep % 25 == 0 or ep == 249: print(f"ep {ep}: loss={tot/len(TR):.4f} train={acc(TR):.3f} VAL={va:.3f}", flush=True)
print(f"BEST val={best:.3f} at ep {bep} | coupling-only val={base_acc(VA):.3f}", flush=True)
m.load_state_dict(bstate); torch.save({"state": bstate}, B / "residual_big.pt")
# ---- (10,10) feasibility ----
print("\n=== FEASIBILITY C2H6 (10,10) ===", flush=True)
b = mol_db.MOL_DB["C2H6"]
H, nq = qml.qchem.molecular_hamiltonian(b["symbols"], np.array(b["coords"], float), active_electrons=10, active_orbitals=10, basis="sto-3g", method="pyscf")
hf = qml.qchem.hf_state(10, nq); occ_set, vir_set = ge.hf_occ_virt_sets(10, nq)
bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
_, dbl = qml.qchem.excitations(10, nq); poolD = [("D", tuple(w)) for w in dbl]
g10 = dict(didx=list(range(len(poolD))), info={i: dict(w=poolD[i][1], c=abs(coup.get(tuple(poolD[i][1]), coup.get(tuple(sorted(poolD[i][1])), 0.0))), og=frozenset(x for x in poolD[i][1] if hf[x] == 1), vg=frozenset(x for x in poolD[i][1] if hf[x] == 0)) for i in range(len(poolD))})
g10["cmax"] = max(g10["info"][i]["c"] for i in g10["didx"]) + 1e-12
occ_hf = np.array([1.0 if hf[x] else 0.0 for x in range(nq)])
cand, feat, base = cand_features([], g10, occ_hf); m.eval()
with torch.no_grad(): sc = m(torch.tensor(feat, dtype=torch.float32), torch.tensor(base, dtype=torch.float32)).numpy()
mt = np.argsort(-sc)[:10]; ct = np.argsort(-base)[:10]
print(f"  step-0 picks max-coupling? {mt[0]==ct[0]}  top-10 overlap={len(set(mt)&set(ct))}/10  mean|resid|={np.abs(sc-base).mean():.4f}")
print("DONE retrain_residual", flush=True)
