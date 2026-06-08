#!/usr/bin/env python3
"""Decisive test of the tensor-network (low-rank) 2-RDM approximation for operator selection.
For each held-out (6,6) molecule, take the EXACT particle-particle 2-RDM M (66x66, PSD) and form
its optimal rank-r PSD truncation M_r (top-r eigencomponents = Eckart-Young optimum = an UPPER
bound on any MPS/TN bond-dimension approximation). Measure (i) Frobenius fidelity and (ii)
operators-to-chemical-accuracy when ranking by the truncated 2-RDM's off-diagonal block. Shows
whether TN compression preserves the selection signal (which is only ~1.8% of the 2-RDM norm).
"""
import sys, json, statistics as st
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("scripts", "src", "src/model"):
    sys.path.insert(0, str(ROOT / p))
import adapt_compare as A
import mol_db
B = ROOT / "outputs/phase1_20260531_085133"

dat = np.load(B / "rdm2_data_66.npz", allow_pickle=True)
mols = list(dat["mols"]); M = dat["M"]; HF = dat["hf"]; PAIRS = [tuple(p) for p in dat["pairs"]]
PIDX = {pq: k for k, pq in enumerate(PAIRS)}

traj = json.load(open(B / "traj_66_full.json"))
order_mols = [d["mol"] for d in traj]
np.random.default_rng(0).shuffle(order_mols)
val = set(m for m in order_mols[:20] if m.endswith("_66"))
vi = [i for i, m in enumerate(mols) if m in val]

def trunc(Msym, r):
    w, V = np.linalg.eigh(Msym)              # ascending eigenvalues (PSD -> >=0)
    w = np.clip(w, 0, None)
    idx = np.argsort(w)[::-1][:r]            # top-r components
    return (V[:, idx] * w[idx]) @ V[:, idx].T

def order_from_M(mol, Mr, hf):
    H, nq, fci, hf2, pool, energy = A.setup(mol)
    hf = np.asarray(hf, int); sc = []
    for (typ, w) in pool:
        if typ != "D": sc.append(-1.0); continue
        o = tuple(sorted(x for x in w if hf[x] == 1)); v = tuple(sorted(x for x in w if hf[x] == 0))
        sc.append(abs(Mr[PIDX[o], PIDX[v]]) if (len(o) == 2 and len(v) == 2 and o in PIDX and v in PIDX) else -1.0)
    return list(np.argsort(sc)[::-1])

RANKS = [1, 2, 4, 8, 16, 32, 66]
agg = {r: dict(ops=[], chem=0, fro=[]) for r in RANKS}
for i in vi:
    mol = mols[i]; Mt = M[i]
    line = f"{mol:18s}"
    for r in RANKS:
        Mr = trunc(Mt, r)
        fro = np.linalg.norm(Mr - Mt) / np.linalg.norm(Mt)
        rr = A.run(mol, "policy", policy_order=order_from_M(mol, Mr, HF[i]), max_ops=50)
        agg[r]["ops"].append(rr["n_ops"]); agg[r]["chem"] += int(rr["chem"]); agg[r]["fro"].append(fro)
        line += f"  r{r}:{rr['n_ops']}{'' if rr['chem'] else 'x'}"
    print(line, flush=True)

print("\nrank |  Frob-err  | chem-acc | mean ops")
for r in RANKS:
    a = agg[r]; ok = [o for o, c in zip(a["ops"], [True]*len(a["ops"])) if True]
    print(f"  {r:3d} |   {st.mean(a['fro']):.3f}    |  {a['chem']:2d}/{len(vi)}   |  {st.mean(a['ops']):.2f}", flush=True)
print(f"\n(reference: exact-2RDM full-rank=66, coupling readout mean=7.06 / 16 of 16)")
json.dump({str(r): agg[r] for r in RANKS}, open(B / "tn_truncation_66.json", "w"), indent=1, default=float)
print("DONE", flush=True)
