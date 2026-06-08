#!/usr/bin/env python3
"""Evaluate the trained Set-Transformer residual as an actual SELECTOR in incremental
construction on HELD-OUT molecules, and compare operators-to-chemical-accuracy against
the training-free coupling readout. (top-1 agreement is not the paper metric; operator
count is.)"""
import sys, json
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
SF, DF, D = 13, 4, 64; FIN = SF + DF; CHEM = 1.6

def eps_so(mol, ae, ao):
    e = mol_db.MOL_DB[mol]
    m = gto.M(atom=[[s, tuple(float(x) for x in c)] for s, c in zip(e["symbols"], e["coords"])],
              basis="sto-3g", unit="Angstrom", verbose=0)
    mf = scf.RHF(m); mf.kernel(); nc = (m.nelectron - ae)//2
    return np.repeat(np.asarray(mf.mo_energy)[nc:nc+ao], 2)

def setup_feats(key):
    H, nq, fci, hf, pool, energy = A.setup(key)
    ae = mol_db.MOL_DB[key]["ae"]; ao = mol_db.MOL_DB[key]["ao"]
    occ_set, vir_set = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    z_w, corr_w, Adj = ge.h_stats_and_adjacency_from_H(H, nq)
    z_w = np.asarray(z_w, float); corr_w = np.asarray(corr_w, float); Adj = np.asarray(Adj, float)
    zmax = z_w.max()+1e-12; cwmax = corr_w.max()+1e-12; amax = Adj.max()+1e-12
    eps = eps_so(key, ae, ao); emax = np.abs(eps).max()+1e-12
    didx = [i for i, (t, w) in enumerate(pool) if t == "D"]; info = {}
    for i in didx:
        w = pool[i][1]; c = abs(coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0)))
        og = [x for x in w if hf[x] == 1]; vg = [x for x in w if hf[x] == 0]
        info[i] = dict(w=w, c=c, og=frozenset(og), vg=frozenset(vg), ol=og, vl=vg)
    cmax = max((info[i]["c"] for i in didx), default=1.0)+1e-12; sfeat = {}
    for i in didx:
        di = info[i]; o = di["ol"]; v = di["vl"]
        eo = sorted(eps[x] for x in o)+[0.0]*(2-len(o)); ev = sorted(eps[x] for x in v)+[0.0]*(2-len(v))
        de = sum(ev)-sum(eo); zo = sum(z_w[x] for x in o)/zmax; zv = sum(z_w[x] for x in v)/zmax
        co = sum(corr_w[x] for x in o)/cwmax; cv = sum(corr_w[x] for x in v)/cwmax
        a_ov = sum(Adj[x, y] for x in o for y in v)/amax
        sfeat[i] = np.array([di["c"]/cmax, eo[0]/emax, eo[1]/emax, ev[0]/emax, ev[1]/emax,
                             de/emax, (di["c"]/cmax)/(abs(de)/emax+1e-3), zo, zv, co, cv, a_ov,
                             len(didx)/360.0], float)
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev)
    def occq(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        return [qml.expval(qml.PauliZ(k)) for k in range(nq)]
    return dict(nq=nq, hf=hf, pool=pool, didx=didx, info=info, cmax=cmax, sfeat=sfeat,
                occq=occq, energy=energy, fci=fci)

def dyn_feats(S, g, occ_vec):
    info = g["info"]; npool = len(g["didx"]); sel_og = [info[s]["og"] for s in S]; sel_vg = [info[s]["vg"] for s in S]
    cand = [i for i in g["didx"] if i not in S]; dyn = []
    for i in cand:
        di = info[i]; avail = 1.0
        for x in di["ol"]: avail *= max(occ_vec[x], 0.0)
        for x in di["vl"]: avail *= max(1.0-occ_vec[x], 0.0)
        oo = sum(1 for s in sel_og if s & di["og"])/len(S) if S else 0.0
        ov = sum(1 for s in sel_vg if s & di["vg"])/len(S) if S else 0.0
        dyn.append([avail, oo, ov, len(S)/npool])
    base = np.array([info[i]["c"]/g["cmax"] for i in cand], float)
    sfe = np.stack([g["sfeat"][i] for i in cand])
    return cand, np.concatenate([sfe, np.array(dyn, float)], axis=1), base

class SAB(nn.Module):
    def __init__(self, d, h=4):
        super().__init__(); self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)); self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
    def forward(self, x):
        a, _ = self.att(x, x, x); x = self.n1(x+a); return self.n2(x+self.ff(x))
class SetResidual(nn.Module):
    def __init__(self, fin=FIN, d=D):
        super().__init__(); self.proj = nn.Linear(fin, d); self.blocks = nn.ModuleList([SAB(d), SAB(d)]); self.head = nn.Linear(d, 1)
    def forward(self, feat, base):
        x = self.proj(feat).unsqueeze(0)
        for b in self.blocks: x = b(x)
        return base + self.head(x).squeeze(0).squeeze(-1)

def t(x): return torch.tensor(x, dtype=torch.float32)
def run_set(mol, model, max_ops=50):
    g = setup_feats(mol); S = []; theta = []
    for step in range(max_ops):
        if not S: occ_vec = np.array([1.0 if g["hf"][x] else 0.0 for x in range(g["nq"])])
        else:
            Z = np.array(g["occq"](pnp.array(theta), [g["pool"][s] for s in S]), float); occ_vec = (1-Z)/2
        cand, feat, base = dyn_feats(S, g, occ_vec)
        with torch.no_grad(): sc = model(t(feat), t(base)).numpy()
        nxt = cand[int(np.argmax(sc))]; S.append(nxt)
        theta, E, fc = A.opt(g["energy"], [g["pool"][i] for i in S], list(theta)+[0.0])
        if abs(E-g["fci"])*1000 <= CHEM: return len(S), abs(E-g["fci"])*1000, True
    return len(S), abs(E-g["fci"])*1000, False

ck = torch.load(B/"residual_set.pt", map_location="cpu"); model = SetResidual(); model.load_state_dict(ck["state"]); model.eval()
traj = json.load(open(B/"traj_66_full.json"))
for i in range(10):
    f = B/f"traj_88_{i}.json"
    if f.exists(): traj += json.load(open(f))
mols = [d["mol"] for d in traj]; np.random.default_rng(0).shuffle(mols)
val = set(mols[:20])
heldout_66 = sorted(m for m in val if m.endswith("_66"))
print("held-out (6,6) molecules:", heldout_66, flush=True)
import statistics as st
rows = []
for mol in heldout_66:
    ns, es, cs = run_set(mol, model)
    rg = A.run(mol, "graph", max_ops=50)
    rows.append((mol, ns, cs, rg["n_ops"], rg["chem"]))
    print(f"{mol:18s} set={ns:2d}(chem={cs})  coupling={rg['n_ops']:2d}(chem={rg['chem']})", flush=True)
sok = [r[1] for r in rows if r[2]]; cok = [r[3] for r in rows if r[4]]
print(f"\nHELD-OUT (6,6): set-transformer mean={st.mean(sok):.2f} ({len(sok)}/{len(rows)})  |  coupling mean={st.mean(cok):.2f} ({len(cok)}/{len(rows)})")
json.dump([dict(mol=r[0], set_ops=r[1], set_chem=r[2], coup_ops=r[3], coup_chem=r[4]) for r in rows], open(B/"set_eval_66.json", "w"), indent=1)
print("DONE")
