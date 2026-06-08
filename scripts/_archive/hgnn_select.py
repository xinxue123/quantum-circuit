#!/usr/bin/env python3
"""v1 of a GENERAL operator-selection model: a heterogeneous-graph GNN that scores
excitation edges, using only SCALE-INVARIANT features (orbital occ/virt one-hot;
per-molecule-normalized coupling) so it transfers across active-space sizes. Dynamic
refinement = selected excitation edges inject their amplitude into their occ/virt-pair
endpoints (graph-native "explaining away"). Trained by teacher-forcing on ADAPT
trajectories. Includes a CHEAP feasibility analysis (held-out top-1 + (10,10) transfer)
BEFORE any 20-qubit VQE."""
import sys, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
import gym_env_adapt as ge, mol_db

# ---------- scale-invariant graph features for a molecule (no VQE) ----------
def graph_of(symbols, coords, ae, ao):
    H, nq = qml.qchem.molecular_hamiltonian(symbols, np.array(coords, float),
              active_electrons=ae, active_orbitals=ao, basis="sto-3g", method="pyscf")
    occ, vir = ge.hf_occ_virt_sets(ae, nq)
    occ = sorted(occ); vir = sorted(vir)
    bk = ge.collect_double_candidates_with_coeff(H, occ, vir)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    _, dbl = qml.qchem.excitations(ae, nq)
    occ_pairs = [tuple(sorted(p)) for p in __import__("itertools").combinations(occ, 2)]
    vir_pairs = [tuple(sorted(p)) for p in __import__("itertools").combinations(vir, 2)]
    opi = {p: i for i, p in enumerate(occ_pairs)}; vpi = {p: i for i, p in enumerate(vir_pairs)}
    orb_occ = {k: 1 for k in occ}
    cands = []  # (pool_idx_in_doubles, occ_pair_idx, vir_pair_idx, coupling)
    for idx, w in enumerate(dbl):
        w = tuple(w)
        o = tuple(sorted([x for x in w if x in occ])); v = tuple(sorted([x for x in w if x in vir]))
        if len(o) != 2 or len(v) != 2 or o not in opi or v not in vpi:
            continue
        c = coup.get(w, coup.get(tuple(sorted(w)), 0.0))
        cands.append((idx, opi[o], vpi[v], c))
    cmax = max([c for *_, c in cands], default=1.0) + 1e-12
    return dict(nq=nq, occ=occ, vir=vir, occ_pairs=occ_pairs, vir_pairs=vir_pairs,
                orb_occ=orb_occ, cands=cands, cmax=cmax,
                idx2cand={c[0]: k for k, c in enumerate(cands)})

# ---------- model ----------
class HGNN(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.orb = nn.Sequential(nn.Linear(2, d), nn.ReLU())
        self.op = nn.Sequential(nn.Linear(d, d), nn.ReLU())
        self.vp = nn.Sequential(nn.Linear(d, d), nn.ReLU())
        self.sel = nn.Sequential(nn.Linear(1, d), nn.ReLU())   # amplitude -> message
        self.edge = nn.Sequential(nn.Linear(2 * d + 1, d), nn.ReLU())
        self.score = nn.Linear(d, 1)
        self.d = d
    def forward(self, g, selected):
        nq = g["nq"]; dev = next(self.parameters()).device
        xorb = torch.zeros(nq, 2)
        for k in range(nq):
            xorb[k, 0 if g["orb_occ"].get(k, 0) else 1] = 1.0   # [is_occ, is_virt]
        h = self.orb(xorb)
        hop = torch.stack([self.op(h[i] + h[j]) for (i, j) in g["occ_pairs"]]) if g["occ_pairs"] else torch.zeros(0, self.d)
        hvp = torch.stack([self.vp(h[a] + h[b]) for (a, b) in g["vir_pairs"]]) if g["vir_pairs"] else torch.zeros(0, self.d)
        # inject selection state (dynamic refinement)
        if selected:
            msg_op = torch.zeros_like(hop); msg_vp = torch.zeros_like(hvp)
            for (pool_idx, amp) in selected:
                k = g["idx2cand"].get(pool_idx)
                if k is None: continue
                _, pi, vi, _ = g["cands"][k]
                m = self.sel(torch.tensor([amp], dtype=torch.float32))
                msg_op[pi] = msg_op[pi] + m; msg_vp[vi] = msg_vp[vi] + m
            hop = hop + msg_op; hvp = hvp + msg_vp
        # score candidate edges
        feats = []
        for (pool_idx, pi, vi, c) in g["cands"]:
            cn = c / g["cmax"]
            feats.append(torch.cat([hop[pi], hvp[vi], torch.tensor([cn], dtype=torch.float32)]))
        Z = self.edge(torch.stack(feats))
        return self.score(Z).squeeze(-1)   # [n_cands]

# ---------- assemble training examples from recorded ADAPT trajectories ----------
traj = json.load(open(ROOT / "outputs/phase1_20260531_085133/traj_66.json"))
GRAPHS = {}
def get_graph(key):
    if key not in GRAPHS:
        e = mol_db.MOL_DB[key]; GRAPHS[key] = graph_of(e["symbols"], e["coords"], e["ae"], e["ao"])
    return GRAPHS[key]

def examples(keys):
    out = []
    for d in traj:
        if d["mol"] not in keys: continue
        g = get_graph(d["mol"]); seq = d["seq"]
        sel = []
        for k, step in enumerate(seq):
            cand_pool_idx = [c[0] for c in g["cands"]]
            if step["idx"] not in g["idx2cand"]:
                sel.append((step["idx"], 0.0)); continue
            label = g["idx2cand"][step["idx"]]
            sel_state = [(sel[j][0], seq[k-1]["theta"][j]) for j in range(len(sel))] if k > 0 else []
            out.append((d["mol"], sel_state, label))
            sel.append((step["idx"], 0.0))
    return out

allkeys = [d["mol"] for d in traj]
val_keys = set(allkeys[-2:]); train_keys = set(allkeys[:-2])
TR = examples(train_keys); VA = examples(val_keys)
print(f"train molecules={len(train_keys)} examples={len(TR)} | val molecules={len(val_keys)} examples={len(VA)}", flush=True)

torch.manual_seed(0)
m = HGNN(); opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4); lf = nn.CrossEntropyLoss()
def acc(ex):
    m.eval(); c = 0
    with torch.no_grad():
        for mol, sel, lab in ex:
            if int(m(get_graph(mol), sel).argmax()) == lab: c += 1
    return c / max(len(ex), 1)
for ep in range(300):
    m.train(); np.random.shuffle(TR); opt.zero_grad(); tot = 0.0
    for mol, sel, lab in TR:
        logits = m(get_graph(mol), sel)
        loss = lf(logits.unsqueeze(0), torch.tensor([lab])); loss.backward(); tot += float(loss)
    opt.step()
    if ep % 50 == 0 or ep == 299:
        print(f"ep {ep}: loss={tot/len(TR):.4f} train-acc={acc(TR):.3f} VAL-acc={acc(VA):.3f}", flush=True)
torch.save({"state": m.state_dict(), "d": m.d}, ROOT / "outputs/phase1_20260531_085133/hgnn_model.pt")

# ---------- FEASIBILITY: (10,10) transfer, no VQE ----------
print("\n=== FEASIBILITY: transfer to C2H6 (10,10), no VQE ===", flush=True)
b = mol_db.MOL_DB["C2H6"]; g10 = graph_of(b["symbols"], b["coords"], 10, 10)
m.eval()
with torch.no_grad():
    s0 = m(g10, []).numpy()
coup = np.array([c[3] for c in g10["cands"]])
mtop = np.argsort(-s0)[:10]; ctop = np.argsort(-coup)[:10]
print(f"  #cands={len(g10['cands'])}  no feature explosion: max|score|={np.abs(s0).max():.3f}")
print(f"  step-0 model top-1 coupling={coup[mtop[0]]:.4f} (max={coup.max():.4f}); picks max-coupling? {mtop[0]==ctop[0]}")
print(f"  step-0 top-10 overlap with coupling: {len(set(mtop)&set(ctop))}/10")
# does selection state change the ranking? (dynamic refinement active?)
sel_demo = [(g10['cands'][ctop[0]][0], 0.05), (g10['cands'][ctop[1]][0], 0.05)]
with torch.no_grad():
    s1 = m(g10, sel_demo).numpy()
print(f"  ranking shifts when 2 ops marked selected? mean|Δscore|={np.abs(s1-s0).mean():.4f}  Kendall-changed top-5: {len(set(np.argsort(-s0)[:5])^set(np.argsort(-s1)[:5]))//2}")
print("DONE hgnn feasibility", flush=True)
