#!/usr/bin/env python3
"""Generate ADAPT-VQE trajectories (doubles-only) in a format for the contextual
trajectory model: per molecule, the pool features and the sequence of ADAPT-chosen
operators with the converged amplitudes at each step. Labels = ADAPT's gradient choice."""
import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane import numpy as pnp
import adapt_compare as A
import gym_env_adapt as ge
import mol_db

def feats(H, nq, ae, pool):
    occ, vir = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ, vir)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    zc = ge.h_stats_and_adjacency_from_H(H, nq); z_w = np.asarray(zc[0], float); cw = np.asarray(zc[1], float)
    didx = [i for i, (t, w) in enumerate(pool) if t == "D"]
    pf = {}
    for i in didx:
        t, w = pool[i]
        cs = coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
        pf[i] = [float(cs)] + [float(z_w[k]) for k in w] + [float(cw[k]) for k in w]
    return didx, pf

def gen(key, max_ops=40):
    H, nq, fci, hf, pool, energy = A.setup(key)
    ae = mol_db.MOL_DB[key]["ae"]
    didx, pf = feats(H, nq, ae, pool)
    sel, theta, seq = [], [], []
    for step in range(max_ops):
        remaining = [i for i in didx if i not in sel]
        if not remaining:
            break
        base = [pool[i] for i in sel]; best, bg = remaining[0], -1.0
        for i in remaining:
            x = pnp.array(list(theta) + [0.0], requires_grad=True)
            g = float(np.array(qml.grad(energy)(x, base + [pool[i]]), dtype=float)[-1])
            if abs(g) > bg:
                bg, best = abs(g), i
        sel.append(best)
        theta, E, fc = A.opt(energy, [pool[i] for i in sel], list(theta) + [0.0])
        seq.append({"idx": int(best), "theta": [float(t) for t in theta]})
        if abs(E - fci) * 1000 <= 1.6:
            break
    return {"mol": key, "nq": nq, "ae": ae, "poolfeat": {str(k): v for k, v in pf.items()}, "seq": seq}

keys = [k for k in mol_db.MOL_DB if k.endswith("_66")][:12]
out = []
for k in keys:
    t = time.time()
    try:
        d = gen(k); out.append(d)
        print(f"{k}: nq={d['nq']} steps={len(d['seq'])} ({time.time()-t:.0f}s)", flush=True)
    except Exception as ex:
        print(f"{k}: ERR {str(ex)[:80]}", flush=True)
Path(ROOT / "outputs/phase1_20260531_085133/traj_66.json").write_text(json.dumps(out))
print(f"WROTE traj_66.json ({len(out)} molecules, {sum(len(d['seq']) for d in out)} steps)")
