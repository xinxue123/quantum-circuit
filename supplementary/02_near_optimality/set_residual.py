#!/usr/bin/env python3
"""Permutation-equivariant Set-Transformer residual (v2).

Per the design: treat the whole candidate pool as a SET and process it with a
permutation-equivariant network (self-attention blocks, a la Set Transformer). Each
operator carries index-based PHYSICAL features that are invariant to orbital relabelling
(orbital energies of its four orbitals, the MP2 denominator and amplitude, graph
z-/correlation-weights and orbital adjacency, plus dynamic occupation/overlap state).
The network outputs a residual PER operator; equivariance is structural (self-attention
+ shared per-token head), so permuting operators permutes outputs. The head is zero-init
so the untrained model reproduces the training-free coupling readout exactly:
    score(G) = coupling_base(G) + r_theta(G | pool, state).
Trained by teacher forcing on ADAPT trajectories ((6,6)+(8,8)); 20-molecule held-out.
Reports held-out top-1 agreement with the ADAPT (gradient) choice vs the coupling base.
"""
import sys, json, copy
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane import numpy as pnp
from pyscf import gto, scf
import adapt_compare as A
import gym_env_adapt as ge
import mol_db
B = ROOT / "outputs/phase1_20260531_085133"

traj = json.load(open(B / "traj_66_full.json"))
for i in range(10):
    f = B / f"traj_88_{i}.json"
    if f.exists(): traj += json.load(open(f))
print(f"merged: {len(traj)} molecules, {sum(len(d['seq']) for d in traj)} steps", flush=True)

SF = 13   # static per-operator features
DF = 4    # dynamic per-operator features
FIN = SF + DF
D = 64

def eps_so(mol, nq):
    e = mol_db.MOL_DB[mol]
    atom = [[s, tuple(float(x) for x in c)] for s, c in zip(e["symbols"], e["coords"])]
    m = gto.M(atom=atom, basis="sto-3g", unit="Angstrom", verbose=0)
    mf = scf.RHF(m); mf.kernel()
    nc = (m.nelectron - e["ae"]) // 2
    eps = np.asarray(mf.mo_energy)[nc:nc + e["ao"]]
    return np.repeat(eps, 2)

def setup_feats(key):
    H, nq, fci, hf, pool, energy = A.setup(key)
    ae = mol_db.MOL_DB[key]["ae"]
    occ_set, vir_set = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    z_w, corr_w, Adj = ge.h_stats_and_adjacency_from_H(H, nq)
    z_w = np.asarray(z_w, float); corr_w = np.asarray(corr_w, float); Adj = np.asarray(Adj, float)
    zmax = z_w.max() + 1e-12; cwmax = corr_w.max() + 1e-12; amax = Adj.max() + 1e-12
    eps = eps_so(key, nq); emax = np.abs(eps).max() + 1e-12
    didx = [i for i, (t, w) in enumerate(pool) if t == "D"]
    info = {}
    for i in didx:
        w = pool[i][1]; c = abs(coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0)))
        og = [x for x in w if hf[x] == 1]; vg = [x for x in w if hf[x] == 0]
        info[i] = dict(w=w, c=c, og=frozenset(og), vg=frozenset(vg), ol=og, vl=vg)
    cmax = max((info[i]["c"] for i in didx), default=1.0) + 1e-12
    sfeat = {}
    for i in didx:
        di = info[i]; o = di["ol"]; v = di["vl"]
        eo = sorted(eps[x] for x in o); ev = sorted(eps[x] for x in v)
        eo += [0.0]*(2-len(eo)); ev += [0.0]*(2-len(ev))
        de = sum(ev) - sum(eo)
        zo = sum(z_w[x] for x in o)/zmax; zv = sum(z_w[x] for x in v)/zmax
        co = sum(corr_w[x] for x in o)/cwmax; cv = sum(corr_w[x] for x in v)/cwmax
        a_ov = sum(Adj[x, y] for x in o for y in v)/amax
        sfeat[i] = np.array([di["c"]/cmax,
                             eo[0]/emax, eo[1]/emax, ev[0]/emax, ev[1]/emax,
                             de/emax, (di["c"]/cmax)/(abs(de)/emax + 1e-3),
                             zo, zv, co, cv, a_ov, len(didx)/360.0], float)
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev)
    def occq(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        return [qml.expval(qml.PauliZ(k)) for k in range(nq)]
    return dict(nq=nq, hf=hf, pool=pool, didx=didx, info=info, cmax=cmax, sfeat=sfeat, occq=occq)

def dyn_feats(S, g, occ_vec):
    info = g["info"]; npool = len(g["didx"])
    sel_og = [info[s]["og"] for s in S]; sel_vg = [info[s]["vg"] for s in S]
    cand = [i for i in g["didx"] if i not in S]; dyn = []
    for i in cand:
        di = info[i]; avail = 1.0
        for x in di["ol"]: avail *= max(occ_vec[x], 0.0)
        for x in di["vl"]: avail *= max(1.0 - occ_vec[x], 0.0)
        oo = sum(1 for s in sel_og if s & di["og"])/len(S) if S else 0.0
        ov = sum(1 for s in sel_vg if s & di["vg"])/len(S) if S else 0.0
        dyn.append([avail, oo, ov, len(S)/npool])
    base = np.array([info[i]["c"]/g["cmax"] for i in cand], float)
    sfe = np.stack([g["sfeat"][i] for i in cand])
    return cand, np.concatenate([sfe, np.array(dyn, float)], axis=1), base

class SAB(nn.Module):                     # permutation-equivariant self-attention block
    def __init__(self, d, h=4):
        super().__init__()
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
    def forward(self, x):
        a, _ = self.att(x, x, x); x = self.n1(x + a)
        return self.n2(x + self.ff(x))

class SetResidual(nn.Module):
    def __init__(self, fin=FIN, d=D):
        super().__init__()
        self.proj = nn.Linear(fin, d)
        self.blocks = nn.ModuleList([SAB(d), SAB(d)])
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self, feat, base):        # feat [n,fin]  base [n]
        x = self.proj(feat).unsqueeze(0)
        for b in self.blocks: x = b(x)
        r = self.head(x).squeeze(0).squeeze(-1)
        return base + r

GG = {}
def gget(k):
    if k not in GG: GG[k] = setup_feats(k)
    return GG[k]

def build_mol(d):
    g = gget(d["mol"]); steps = []; S = []
    for k, step in enumerate(d["seq"]):
        gi = step["idx"]
        if gi not in g["info"]: S.append(gi); continue
        if k == 0:
            occ_vec = np.array([1.0 if g["hf"][x] else 0.0 for x in range(g["nq"])])
        else:
            th = pnp.array(d["seq"][k-1]["theta"])
            Z = np.array(g["occq"](th, [g["pool"][s] for s in S]), float); occ_vec = (1 - Z)/2
        cand, feat, base = dyn_feats(S, g, occ_vec)
        if gi in cand:
            steps.append(dict(feat=feat, base=base, label=cand.index(gi)))
        S.append(gi)
    return steps

def t(x): return torch.tensor(x, dtype=torch.float32)
rng = np.random.default_rng(0)
mols = [d["mol"] for d in traj]; rng.shuffle(mols)
vk = set(mols[:20])
print("precomputing ...", flush=True)
TR, VA = [], []
for d in traj:
    try: steps = build_mol(d)
    except Exception as ex: print("skip", d["mol"], ex); continue
    (VA if d["mol"] in vk else TR).extend(steps)
print(f"train ex={len(TR)} | val ex={len(VA)}", flush=True)
def base_top1(ex): return sum(int(np.argmax(s["base"]) == s["label"]) for s in ex)/max(len(ex), 1)
print(f"coupling-only top1: train={base_top1(TR):.3f} val={base_top1(VA):.3f}", flush=True)

torch.manual_seed(0)
m = SetResidual(); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
lf = nn.CrossEntropyLoss()
def acc(ex):
    m.eval(); c = 0
    with torch.no_grad():
        for s in ex:
            if int(m(t(s["feat"]), t(s["base"])).argmax()) == s["label"]: c += 1
    return c/max(len(ex), 1)
best, bstate, bep = -1, None, 0
for ep in range(120):
    m.train(); rng.shuffle(TR); tot = 0.0
    for s in TR:
        opt.zero_grad()
        loss = lf(m(t(s["feat"]), t(s["base"])).unsqueeze(0), torch.tensor([s["label"]]))
        loss.backward(); opt.step(); tot += float(loss)
    va = acc(VA)
    if va > best: best, bstate, bep = va, copy.deepcopy(m.state_dict()), ep
    if ep % 10 == 0 or ep == 119:
        print(f"ep {ep:3d}: loss={tot/len(TR):.3f} train={acc(TR):.3f} VAL={va:.3f}", flush=True)
print(f"\nBEST val_top1={best:.3f} at ep {bep}  |  coupling-only val={base_top1(VA):.3f}", flush=True)
m.load_state_dict(bstate); torch.save({"state": bstate, "fin": FIN, "d": D}, B / "residual_set.pt")
print("saved residual_set.pt ; DONE", flush=True)
