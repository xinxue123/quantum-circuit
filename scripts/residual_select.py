#!/usr/bin/env python3
"""v3: RESIDUAL operator-selection model. score(G) = coupling_norm(G) + r_theta(G | S),
where r_theta is a zero-initialized residual fed only scale-invariant features:
  - avail = n_i n_j (1-n_a)(1-n_b)   (dynamic occupation availability, from the graph)
  - orbital-overlap of G with already-selected gates (occ/virt/any)  (inter-gate effect)
  - fraction of pool selected (progress)
Because r is zero-init, the untrained model == the static coupling readout (recovers the
prior by construction); training only learns the dynamic CORRECTION toward ADAPT's
choices. Trained by teacher-forcing on ADAPT trajectories; cheap feasibility before VQE."""
import sys, json, itertools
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

def setup_feats(key):
    H, nq, fci, hf, pool, energy = A.setup(key)
    ae = mol_db.MOL_DB[key]["ae"]
    occ_set, vir_set = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    didx = [i for i, (t, w) in enumerate(pool) if t == "D"]
    info = {}
    for i in didx:
        w = pool[i][1]
        c = coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
        og = frozenset(x for x in w if hf[x] == 1); vg = frozenset(x for x in w if hf[x] == 0)
        info[i] = dict(w=w, c=abs(c), og=og, vg=vg)
    cmax = max([info[i]["c"] for i in didx], default=1.0) + 1e-12
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev)
    def occq(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        return [qml.expval(qml.PauliZ(k)) for k in range(nq)]
    return dict(H=H, nq=nq, fci=fci, hf=hf, pool=pool, energy=energy, didx=didx, info=info,
                cmax=cmax, occq=occq)

def cand_features(S, g, occ_vec):
    """S = list of selected pool-idx. occ_vec = n_k array. Returns (cand_idx_list, feat[N,6], base[N])."""
    info = g["info"]; didx = g["didx"]; npool = len(didx)
    sel_og = [info[s]["og"] for s in S]; sel_vg = [info[s]["vg"] for s in S]
    cand = [i for i in didx if i not in S]
    feats = []; base = []
    for i in cand:
        di = info[i]; w = di["w"]
        og, vg = di["og"], di["vg"]
        avail = 1.0
        for x in og: avail *= max(occ_vec[x], 0.0)
        for x in vg: avail *= max(1.0 - occ_vec[x], 0.0)
        if S:
            oo = sum(1 for s in sel_og if s & og) / len(S)
            ov = sum(1 for s in sel_vg if s & vg) / len(S)
            oa = sum(1 for k in range(len(S)) if (sel_og[k] | sel_vg[k]) & (og | vg)) / len(S)
        else:
            oo = ov = oa = 0.0
        feats.append([di["c"] / g["cmax"], avail, oo, ov, oa, len(S) / npool])
        base.append(di["c"] / g["cmax"])
    return cand, np.array(feats, float), np.array(base, float)

class Residual(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)  # r==0 at init
    def forward(self, feat, base):
        r = self.net(feat).squeeze(-1)
        return base + r   # score = coupling_norm + residual

# ---- training data: replay ADAPT trajectories, compute occupations + features ----
traj = json.load(open(ROOT / "outputs/phase1_20260531_085133/traj_66.json"))
G = {}
def gg(key):
    if key not in G: G[key] = setup_feats(key)
    return G[key]
def examples(keys):
    ex = []
    for d in traj:
        if d["mol"] not in keys: continue
        g = gg(d["mol"]); S = []
        for k, step in enumerate(d["seq"]):
            if step["idx"] not in g["info"]: S.append(step["idx"]); continue
            if k == 0:
                occ_vec = np.array([1.0 if g["hf"][x] else 0.0 for x in range(g["nq"])])
            else:
                th = d["seq"][k-1]["theta"]
                Z = np.array(g["occq"](pnp.array(th), [g["pool"][s] for s in S]), float)
                occ_vec = (1.0 - Z) / 2.0
            cand, feat, base = cand_features(S, g, occ_vec)
            if step["idx"] not in cand: S.append(step["idx"]); continue
            ex.append((d["mol"], feat, base, cand.index(step["idx"])))
            S.append(step["idx"])
    return ex
allk = [d["mol"] for d in traj]; vk = set(allk[-3:]); tk = set(allk[:-3])
TR = examples(tk); VA = examples(vk)
print(f"train mols={len(tk)} ex={len(TR)} | val mols={len(vk)} ex={len(VA)}", flush=True)
torch.manual_seed(0); m = Residual(); opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-3); lf = nn.CrossEntropyLoss()
def acc(ex):
    m.eval(); c = 0
    with torch.no_grad():
        for mol, feat, base, lab in ex:
            sc = m(torch.tensor(feat, dtype=torch.float32), torch.tensor(base, dtype=torch.float32))
            if int(sc.argmax()) == lab: c += 1
    return c / max(len(ex), 1)
# baseline: pure coupling (base only) top-1 accuracy
def base_acc(ex):
    c = 0
    for mol, feat, base, lab in ex:
        if int(np.argmax(base)) == lab: c += 1
    return c / max(len(ex), 1)
print(f"coupling-only top1: train={base_acc(TR):.3f} val={base_acc(VA):.3f}", flush=True)
best_val, best_state, best_ep = -1.0, None, 0
import copy
for ep in range(300):
    m.train(); np.random.shuffle(TR); opt.zero_grad(); tot = 0.0
    for mol, feat, base, lab in TR:
        sc = m(torch.tensor(feat, dtype=torch.float32), torch.tensor(base, dtype=torch.float32))
        loss = lf(sc.unsqueeze(0), torch.tensor([lab])); loss.backward(); tot += float(loss)
    opt.step()
    va = acc(VA)
    if va > best_val:
        best_val, best_state, best_ep = va, copy.deepcopy(m.state_dict()), ep
    if ep % 50 == 0 or ep == 299:
        print(f"ep {ep}: loss={tot/len(TR):.4f} train-acc={acc(TR):.3f} VAL-acc={va:.3f}", flush=True)
print(f"BEST val-acc={best_val:.3f} at ep {best_ep} (coupling val={base_acc(VA):.3f})", flush=True)
m.load_state_dict(best_state)
torch.save({"state": best_state}, ROOT / "outputs/phase1_20260531_085133/residual_model.pt")

# ---- (10,10) FEASIBILITY (no VQE): does early-stopped residual recover & sensibly refine coupling? ----
print("\n=== FEASIBILITY: C2H6 (10,10), no VQE ===", flush=True)
g10 = setup_feats_nofci = None
b = mol_db.MOL_DB["C2H6"]
H, nq = qml.qchem.molecular_hamiltonian(b["symbols"], np.array(b["coords"], float),
          active_electrons=10, active_orbitals=10, basis="sto-3g", method="pyscf")
hf = qml.qchem.hf_state(10, nq)
occ_set, vir_set = ge.hf_occ_virt_sets(10, nq)
bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
_, dbl = qml.qchem.excitations(10, nq)
poolD = [("D", tuple(w)) for w in dbl]
gg10 = dict(hf=hf, nq=nq, pool=poolD, didx=list(range(len(poolD))),
            info={i: dict(w=poolD[i][1], c=abs(coup.get(tuple(poolD[i][1]), coup.get(tuple(sorted(poolD[i][1])), 0.0))),
                          og=frozenset(x for x in poolD[i][1] if hf[x] == 1), vg=frozenset(x for x in poolD[i][1] if hf[x] == 0)) for i in range(len(poolD))})
gg10["cmax"] = max(gg10["info"][i]["c"] for i in gg10["didx"]) + 1e-12
m.eval()
occ_hf = np.array([1.0 if hf[x] else 0.0 for x in range(nq)])
cand, feat, base = cand_features([], gg10, occ_hf)
with torch.no_grad():
    sc = m(torch.tensor(feat, dtype=torch.float32), torch.tensor(base, dtype=torch.float32)).numpy()
mtop = np.argsort(-sc)[:10]; ctop = np.argsort(-base)[:10]
print(f"  #cands={len(cand)}  step-0 picks max-coupling? {mtop[0]==ctop[0]}  top-10 overlap={len(set(mtop)&set(ctop))}/10")
print(f"  step-0 mean|residual|={np.abs(sc-base).mean():.4f} (should be small at empty context)")
print("WROTE residual_model.pt", flush=True)
