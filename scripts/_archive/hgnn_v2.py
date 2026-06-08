#!/usr/bin/env python3
"""v2 general operator-selection GNN. Orbital nodes now carry scale-invariant AND
discriminating features: occ/virt one-hot, per-molecule z-scored HF orbital energy,
per-molecule z-scored per-orbital aggregated coupling, and 4-dim Laplacian positional
encoding on the orbital coupling graph. Excitation edges carry per-molecule-normalized
coupling. Dynamic refinement via selected-edge amplitude injection. Trained by
teacher-forcing on ADAPT trajectories; cheap feasibility (held-out top-1 + (10,10)
transfer) BEFORE any 20-qubit VQE."""
import sys, json, itertools
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pyscf import gto, scf
import gym_env_adapt as ge, mol_db

def zscore(x):
    x = np.asarray(x, float); s = x.std()
    return (x - x.mean()) / (s + 1e-8)

def lap_pe(W, k=4):
    n = W.shape[0]
    D = np.diag(W.sum(1)); L = D - W
    w, V = np.linalg.eigh(L)
    pe = V[:, 1:1 + k] if n > 1 else np.zeros((n, k))
    if pe.shape[1] < k:
        pe = np.pad(pe, ((0, 0), (0, k - pe.shape[1])))
    # fix sign ambiguity deterministically
    for c in range(pe.shape[1]):
        if pe[np.argmax(np.abs(pe[:, c])), c] < 0:
            pe[:, c] = -pe[:, c]
    return pe

def graph_of(symbols, coords, ae, ao):
    H, nq = qml.qchem.molecular_hamiltonian(symbols, np.array(coords, float),
              active_electrons=ae, active_orbitals=ao, basis="sto-3g", method="pyscf")
    occ, vir = ge.hf_occ_virt_sets(ae, nq); occ = sorted(occ); vir = sorted(vir)
    bk = ge.collect_double_candidates_with_coeff(H, occ, vir)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    _, dbl = qml.qchem.excitations(ae, nq)
    occ_pairs = [tuple(sorted(p)) for p in itertools.combinations(occ, 2)]
    vir_pairs = [tuple(sorted(p)) for p in itertools.combinations(vir, 2)]
    opi = {p: i for i, p in enumerate(occ_pairs)}; vpi = {p: i for i, p in enumerate(vir_pairs)}
    cands = []
    for idx, w in enumerate(dbl):
        w = tuple(w)
        o = tuple(sorted([x for x in w if x in occ])); v = tuple(sorted([x for x in w if x in vir]))
        if len(o) == 2 and len(v) == 2 and o in opi and v in vpi:
            cands.append((idx, opi[o], vpi[v], coup.get(w, coup.get(tuple(sorted(w)), 0.0)), w))
    cmax = max([c[3] for c in cands], default=1.0) + 1e-12
    # ---- spatial-orbital discriminating features (scale-invariant) ----
    nsp = ao
    mol = gto.M(atom=[[s, tuple(map(float, c))] for s, c in zip(symbols, coords)], basis="sto-3g", unit="Bohr", verbose=0)
    mf = scf.RHF(mol); mf.kernel()
    ncore = (mol.nelectron - ae) // 2
    mo_e = np.asarray(mf.mo_energy)[ncore:ncore + ao]
    e_z = zscore(mo_e)                                  # per-orbital energy, within-molecule
    W = np.zeros((nsp, nsp)); ac = np.zeros(nsp)
    for (idx, pi, vi, c, w) in cands:
        sp = sorted(set(x // 2 for x in w))
        for s in sp:
            ac[s] += abs(c)
        for s, t in itertools.combinations(sp, 2):
            W[s, t] += abs(c); W[t, s] += abs(c)
    ac_z = zscore(ac); PE = lap_pe(W, 4)
    def orb_feat(k):
        s = k // 2
        return [1.0 if k in occ else 0.0, 1.0 if k in vir else 0.0, float(e_z[s]), float(ac_z[s])] + [float(x) for x in PE[s]]
    return dict(nq=nq, occ_pairs=occ_pairs, vir_pairs=vir_pairs, cands=cands, cmax=cmax,
                orbfeat=np.array([orb_feat(k) for k in range(nq)], float),
                idx2cand={c[0]: i for i, c in enumerate(cands)})

FDIM = 8
class HGNN(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.orb = nn.Sequential(nn.Linear(FDIM, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.op = nn.Sequential(nn.Linear(d, d), nn.ReLU())
        self.vp = nn.Sequential(nn.Linear(d, d), nn.ReLU())
        self.sel = nn.Sequential(nn.Linear(1, d), nn.ReLU())
        self.edge = nn.Sequential(nn.Linear(2 * d + 1, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.score = nn.Linear(d, 1); self.d = d
    def forward(self, g, selected):
        h = self.orb(torch.tensor(g["orbfeat"], dtype=torch.float32))
        hop = torch.stack([self.op(h[i] + h[j]) for (i, j) in g["occ_pairs"]])
        hvp = torch.stack([self.vp(h[a] + h[b]) for (a, b) in g["vir_pairs"]])
        if selected:
            mo = torch.zeros_like(hop); mv = torch.zeros_like(hvp)
            for (pool_idx, amp) in selected:
                k = g["idx2cand"].get(pool_idx)
                if k is None: continue
                _, pi, vi, _, _ = g["cands"][k]
                m = self.sel(torch.tensor([amp], dtype=torch.float32)); mo[pi] = mo[pi] + m; mv[vi] = mv[vi] + m
            hop = hop + mo; hvp = hvp + mv
        feats = [torch.cat([hop[pi], hvp[vi], torch.tensor([c / g["cmax"]], dtype=torch.float32)])
                 for (idx, pi, vi, c, w) in g["cands"]]
        return self.score(self.edge(torch.stack(feats))).squeeze(-1)

traj = json.load(open(ROOT / "outputs/phase1_20260531_085133/traj_66.json"))
GR = {}
def gg(key):
    if key not in GR:
        e = mol_db.MOL_DB[key]; GR[key] = graph_of(e["symbols"], e["coords"], e["ae"], e["ao"])
    return GR[key]
def examples(keys):
    out = []
    for d in traj:
        if d["mol"] not in keys: continue
        g = gg(d["mol"]); sel = []
        for k, step in enumerate(d["seq"]):
            if step["idx"] not in g["idx2cand"]: sel.append((step["idx"], 0.0)); continue
            ss = [(sel[j][0], d["seq"][k-1]["theta"][j]) for j in range(len(sel))] if k > 0 else []
            out.append((d["mol"], ss, g["idx2cand"][step["idx"]])); sel.append((step["idx"], 0.0))
    return out
allk = [d["mol"] for d in traj]; vk = set(allk[-2:]); tk = set(allk[:-2])
TR = examples(tk); VA = examples(vk)
print(f"train mols={len(tk)} ex={len(TR)} | val mols={len(vk)} ex={len(VA)}", flush=True)
torch.manual_seed(0); m = HGNN(); opt = torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=1e-4); lf = nn.CrossEntropyLoss()
def acc(ex):
    m.eval(); c = 0
    with torch.no_grad():
        for mol, sel, lab in ex:
            if int(m(gg(mol), sel).argmax()) == lab: c += 1
    return c / max(len(ex), 1)
for ep in range(400):
    m.train(); np.random.shuffle(TR); opt.zero_grad(); tot = 0.0
    for mol, sel, lab in TR:
        loss = lf(m(gg(mol), sel).unsqueeze(0), torch.tensor([lab])); loss.backward(); tot += float(loss)
    opt.step()
    if ep % 50 == 0 or ep == 399:
        print(f"ep {ep}: loss={tot/len(TR):.4f} train-acc={acc(TR):.3f} VAL-acc={acc(VA):.3f}", flush=True)
torch.save({"state": m.state_dict(), "d": m.d}, ROOT / "outputs/phase1_20260531_085133/hgnn_v2.pt")
print("\n=== FEASIBILITY: C2H6 (10,10), no VQE ===", flush=True)
b = mol_db.MOL_DB["C2H6"]; g10 = graph_of(b["symbols"], b["coords"], 10, 10); m.eval()
with torch.no_grad(): s0 = m(g10, []).numpy()
coup = np.array([c[3] for c in g10["cands"]])
mtop = np.argsort(-s0)[:10]; ctop = np.argsort(-coup)[:10]
print(f"  #cands={len(g10['cands'])}  max|score|={np.abs(s0).max():.3f} (no explosion)")
print(f"  step-0 top-1 coupling={coup[mtop[0]]:.4f} (max={coup.max():.4f}); picks max-coupling? {mtop[0]==ctop[0]}")
print(f"  step-0 top-10 overlap with coupling: {len(set(mtop)&set(ctop))}/10")
sd = [(g10['cands'][ctop[0]][0], 0.05), (g10['cands'][ctop[1]][0], 0.05)]
with torch.no_grad(): s1 = m(g10, sd).numpy()
print(f"  selection-state changes ranking? mean|d-score|={np.abs(s1-s0).mean():.4f}")
print("DONE hgnn_v2", flush=True)
