#!/usr/bin/env python3
"""Quantitative head-to-head vs a DQAS-style differentiable architecture search
(our adaptation of Zhang et al., Quantum Sci. Technol. 2022), on the SAME molecules,
active spaces, and operator pool as our coupling readout.

DQAS-style: K placement slots, each with a softmax structure distribution over the
operator pool and per-(slot,operator) angles; structure+angles are co-trained by
Monte-Carlo sampling with a REINFORCE (score-function) gradient on the structure logits
and adjoint gradients on the angles. The selected circuit is read out by argmax per slot
(deduplicated) and given a final VQE optimization. We report operators-to-chemical-
accuracy, the SELECTION cost (number of quantum energy/gradient evaluations spent
searching), and note transferability. Compared against ADAPT-VQE gradient and our
graph (coupling) readout via adapt_compare on the identical setup."""
import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane import numpy as pnp
import adapt_compare as A
CHEM = 1.6

def softmax(x):
    z = x - x.max(axis=1, keepdims=True); e = np.exp(z); return e / e.sum(axis=1, keepdims=True)

def dqas(mol, K=8, S=4, T=120, lr_a=0.6, lr_t=0.25, seed=0):
    H, nq, fci, hf, pool, energy = A.setup(mol)
    P = len(pool); rng = np.random.default_rng(seed)
    alpha = np.zeros((K, P)); theta = np.zeros((K, P)); selcost = 0
    for it in range(T):
        probs = softmax(alpha)
        ga = np.zeros((K, P)); gt = np.zeros((K, P)); Es = []
        recs = []
        for _ in range(S):
            idx = [int(rng.choice(P, p=probs[k])) for k in range(K)]
            ops = [pool[i] for i in idx]
            par = pnp.array([theta[k, idx[k]] for k in range(K)], requires_grad=True)
            E = float(energy(par, ops)); selcost += 1
            g = np.array(qml.grad(energy)(par, ops), dtype=float); selcost += 1
            Es.append(E); recs.append((idx, g))
        b = float(np.mean(Es))
        for (idx, g), E in zip(recs, Es):
            for k in range(K):
                oh = np.zeros(P); oh[idx[k]] = 1.0
                ga[k] += (E - b) * (oh - probs[k])
                gt[k, idx[k]] += g[k]
        alpha -= lr_a * ga / S
        theta -= lr_t * gt / S
    # readout: argmax per slot, dedup preserving order
    final = []
    for k in range(K):
        i = int(np.argmax(alpha[k]))
        if i not in final:
            final.append(i)
    ops = [pool[i] for i in final]
    th0 = [theta[k, int(np.argmax(alpha[k]))] for k in range(K)]
    # keep angles aligned with deduped ops
    th0 = []
    seen = []
    for k in range(K):
        i = int(np.argmax(alpha[k]))
        if i not in seen:
            seen.append(i); th0.append(theta[k, i])
    thopt, E, fc = A.opt(energy, ops, th0); selcost += fc
    err = abs(E - fci) * 1000
    return dict(mol=mol, method="DQAS-style(ours)", n_ops=len(ops), err_mHa=round(err, 3),
                chem=bool(err <= CHEM), sel_cost=selcost, pool=P)

MOLS = ["H2O", "CH4", "NH3", "H2S", "CH3F"]
rows = []
for mol in MOLS:
    t = time.time()
    try:
        d = dqas(mol); d["t"] = round(time.time() - t, 1)
    except Exception as ex:
        d = dict(mol=mol, method="DQAS-style(ours)", err=str(ex)[:90])
    rows.append(d); print(json.dumps(d), flush=True)
    for mode in ["gradient", "graph"]:
        try:
            r = A.run(mol, mode, max_ops=40)
            r2 = dict(mol=mol, method=mode, n_ops=r.get("n_ops"), err_mHa=round(r.get("err_mHa", 0), 3),
                      chem=r.get("chem"), sel_cost=r.get("sel_cost"), pool=r.get("pool"))
        except Exception as ex:
            r2 = dict(mol=mol, method=mode, err=str(ex)[:90])
        rows.append(r2); print(json.dumps(r2), flush=True)
Path(ROOT / "outputs/phase1_20260531_085133/dqas_headtohead.json").write_text(json.dumps(rows, indent=2))
print("WROTE dqas_headtohead.json")
