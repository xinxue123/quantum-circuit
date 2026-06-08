#!/usr/bin/env python3
"""Graph-conditioned SEQUENTIAL residual (v1).

Upgrades the static 6-scalar residual MLP in two ways the reviewer asked for:
 (1) per-candidate features are derived from the HETEROGENEOUS GRAPH (coupling on the
     excitation edge; z-weight / correlation-weight of the four orbitals; orbital-orbital
     adjacency A for occ-occ, virt-virt, occ-virt couplings) -> a learned per-molecule
     candidate embedding e_i (better, structure-aware initial data per molecule);
 (2) a GRU over the embeddings of already-selected operators yields a history/context
     state h_t, so the residual is sequential rather than per-step independent.
 score(G) = coupling_base(G) + r_theta(G | graph, history, state),  r_theta zero-init,
 so the untrained model reproduces the training-free coupling readout exactly.
Trained by teacher forcing on ADAPT trajectories ((6,6)+(8,8)), 20-molecule held-out.
Reports held-out top-1 agreement with the ADAPT (gradient) choice vs the coupling
baseline and the old static residual.
"""
import sys, json, copy, time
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
    if f.exists():
        traj += json.load(open(f))
print(f"merged: {len(traj)} molecules, {sum(len(d['seq']) for d in traj)} steps", flush=True)

GF_DIM = 12     # static graph feature dim per candidate
DYN_DIM = 5     # dynamic per-step feature dim
D = 48

def setup_feats(key):
    H, nq, fci, hf, pool, energy = A.setup(key)
    ae = mol_db.MOL_DB[key]["ae"]
    occ_set, vir_set = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    z_w, corr_w, Adj = ge.h_stats_and_adjacency_from_H(H, nq)
    z_w = np.asarray(z_w, float); corr_w = np.asarray(corr_w, float); Adj = np.asarray(Adj, float)
    zmax = z_w.max() + 1e-12; cwmax = corr_w.max() + 1e-12; amax = Adj.max() + 1e-12
    didx = [i for i, (t, w) in enumerate(pool) if t == "D"]
    info = {}
    for i in didx:
        w = pool[i][1]; c = abs(coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0)))
        og = [x for x in w if hf[x] == 1]; vg = [x for x in w if hf[x] == 0]
        info[i] = dict(w=w, c=c, og=frozenset(og), vg=frozenset(vg), ol=og, vl=vg)
    cmax = max((info[i]["c"] for i in didx), default=1.0) + 1e-12
    # static graph feature vector per candidate
    gfeat = {}
    for i in didx:
        di = info[i]; o = di["ol"]; v = di["vl"]
        zo = sum(z_w[x] for x in o) / zmax; zv = sum(z_w[x] for x in v) / zmax
        co = sum(corr_w[x] for x in o) / cwmax; cv = sum(corr_w[x] for x in v) / cwmax
        a_ov = sum(Adj[x, y] for x in o for y in v) / amax
        a_oo = (Adj[o[0], o[1]] if len(o) == 2 else 0.0) / amax
        a_vv = (Adj[v[0], v[1]] if len(v) == 2 else 0.0) / amax
        gfeat[i] = np.array([di["c"]/cmax, zo, zv, co, cv, a_ov, a_oo, a_vv,
                             len(o), len(v), float(nq)/16.0, len(didx)/360.0], float)
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev)
    def occq(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        return [qml.expval(qml.PauliZ(k)) for k in range(nq)]
    pairs = [(a, b) for a in range(nq) for b in range(a + 1, nq)]
    pidx = {(a, b): k for k, (a, b) in enumerate(pairs)}
    @qml.qnode(dev)
    def zzq(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        return [qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)) for (a, b) in pairs]
    return dict(nq=nq, hf=hf, pool=pool, didx=didx, info=info, cmax=cmax,
                gfeat=gfeat, occq=occq, zzq=zzq, pidx=pidx)

def zz(zzvec, pidx, a, b):
    return zzvec[pidx[(a, b)]] if a < b else zzvec[pidx[(b, a)]]

def dyn_features(S, g, occ_vec, zzvec):
    info = g["info"]; npool = len(g["didx"]); pidx = g["pidx"]
    sel_og = [info[s]["og"] for s in S]; sel_vg = [info[s]["vg"] for s in S]
    cand = [i for i in g["didx"] if i not in S]
    dyn = []
    for i in cand:
        di = info[i]; o = di["ol"]; v = di["vl"]; avail = 1.0
        for x in o: avail *= max(occ_vec[x], 0.0)
        for x in v: avail *= max(1.0 - occ_vec[x], 0.0)
        # mean two-body correlation across occ-virt orbital pairs (state-dependent)
        zzov = np.mean([zz(zzvec, pidx, x, y) for x in o for y in v]) if o and v else 0.0
        if S:
            oo = sum(1 for s in sel_og if s & di["og"]) / len(S)
            ov = sum(1 for s in sel_vg if s & di["vg"]) / len(S)
        else:
            oo = ov = 0.0
        dyn.append([avail, zzov, oo, ov, len(S) / npool])
    base = np.array([info[i]["c"] / g["cmax"] for i in cand], float)
    return cand, np.array(dyn, float), base

class SeqResidual(nn.Module):
    def __init__(self, gf=GF_DIM, dyn=DYN_DIM, d=D):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(gf, d), nn.ReLU(), nn.Linear(d, d))
        self.gru = nn.GRUCell(d, d)
        self.head = nn.Sequential(nn.Linear(d + d + dyn, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
    def embed(self, gfeat):           # gfeat: [n, gf] -> [n, d]
        return self.enc(gfeat)
    def step_scores(self, e_cand, h, dyn, base):
        n = e_cand.shape[0]
        hrep = h.expand(n, -1)
        r = self.head(torch.cat([e_cand, hrep, dyn], dim=-1)).squeeze(-1)
        return base + r
    def advance(self, h, e_sel):      # e_sel: [d]
        return self.gru(e_sel.unsqueeze(0), h)

GG = {}
def gget(k):
    if k not in GG: GG[k] = setup_feats(k)
    return GG[k]

def build_mol(d):
    """Precompute, per molecule, the teacher-forcing rollout tensors."""
    g = gget(d["mol"])
    steps = []; S = []
    for k, step in enumerate(d["seq"]):
        gi = step["idx"]
        if gi not in g["info"]:
            S.append(gi); continue
        if k == 0:
            occ_vec = np.array([1.0 if g["hf"][x] else 0.0 for x in range(g["nq"])])
            zzvec = np.array([1.0]*len(g["pidx"]))  # HF product state: <ZiZj>=Zi*Zj
            zzvec = np.array([ (1.0 if g["hf"][a] else -1.0)*(1.0 if g["hf"][b] else -1.0)
                               for (a, b) in sorted(g["pidx"], key=lambda p: g["pidx"][p]) ])
        else:
            th = pnp.array(d["seq"][k-1]["theta"])
            Z = np.array(g["occq"](th, [g["pool"][s] for s in S]), float); occ_vec = (1 - Z) / 2
            zzvec = np.array(g["zzq"](th, [g["pool"][s] for s in S]), float)
        cand, dyn, base = dyn_features(S, g, occ_vec, zzvec)
        if gi in cand:
            gfeat = np.stack([g["gfeat"][c] for c in cand])
            steps.append(dict(cand=cand, gfeat=gfeat, dyn=dyn, base=base,
                              label=cand.index(gi), chosen=gi))
        S.append(gi)
    return g, steps

def t(x): return torch.tensor(x, dtype=torch.float32)

def rollout_loss(model, g, steps, lossf):
    h = torch.zeros(1, D); loss = 0.0; correct = 0; ntot = 0
    for st in steps:
        e_cand = model.embed(t(st["gfeat"]))
        sc = model.step_scores(e_cand, h, t(st["dyn"]), t(st["base"]))
        loss = loss + lossf(sc.unsqueeze(0), torch.tensor([st["label"]]))
        correct += int(sc.argmax().item() == st["label"]); ntot += 1
        e_sel = model.enc(t(g["gfeat"][st["chosen"]]))
        h = model.advance(h, e_sel)
    return loss, correct, ntot

mols = [d["mol"] for d in traj]; rng = np.random.default_rng(0); rng.shuffle(mols)
vk = set(mols[:20]); tk = set(mols[20:])
print("precomputing rollouts ...", flush=True)
TR, VA = [], []
for d in traj:
    try:
        g, steps = build_mol(d)
    except Exception as ex:
        print("skip", d["mol"], ex); continue
    if not steps: continue
    (VA if d["mol"] in vk else TR).append((g, steps))
print(f"train mols={len(TR)} | val mols={len(VA)}", flush=True)

def base_top1(SET):
    c = n = 0
    for g, steps in SET:
        for st in steps:
            c += int(np.argmax(st["base"]) == st["label"]); n += 1
    return c / max(n, 1)
print(f"coupling-only top1: train={base_top1(TR):.3f} val={base_top1(VA):.3f}", flush=True)

torch.manual_seed(0)
model = SeqResidual()
opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
lossf = nn.CrossEntropyLoss()
def eval_top1(SET):
    model.eval(); c = n = 0
    with torch.no_grad():
        for g, steps in SET:
            _, cc, nn_ = rollout_loss(model, g, steps, lossf); c += cc; n += nn_
    return c / max(n, 1)
best, bstate, bep = -1, None, 0
for ep in range(120):
    model.train(); rng.shuffle(TR); tot = 0.0
    for g, steps in TR:
        opt.zero_grad()
        loss, _, _ = rollout_loss(model, g, steps, lossf)
        loss.backward(); opt.step(); tot += float(loss)
    va = eval_top1(VA)
    if va > best: best, bstate, bep = va, copy.deepcopy(model.state_dict()), ep
    if ep % 10 == 0 or ep == 119:
        print(f"ep {ep:3d}: loss/mol={tot/len(TR):.3f} train_top1={eval_top1(TR):.3f} VAL_top1={va:.3f}", flush=True)
print(f"\nBEST val_top1={best:.3f} at ep {bep}  |  coupling-only val={base_top1(VA):.3f}", flush=True)
model.load_state_dict(bstate)
torch.save({"state": bstate, "gf": GF_DIM, "dyn": DYN_DIM, "d": D}, B / "residual_seq.pt")
print("saved residual_seq.pt ; DONE", flush=True)
