#!/usr/bin/env python3
"""Two-stage compromise: coupling-shortlist (Stage 1, cheap O(0)) then exact ADAPT
gradient on the top-K shortlist (Stage 2, O(K) per step). Compares operator count to
chemical accuracy for: static coupling readout (cost 0), hybrid(K) (cost K/step), and
reports the selection cost. Usage: python hybrid_select.py <comma-keys> <K> <max_ops>"""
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
CHEM = 1.6

def run(key, mode, K=16, max_ops=130):
    H, nq, fci, hf, pool, energy = A.setup(key)
    ae = mol_db.MOL_DB[key]["ae"]
    occ_set, vir_set = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ_set, vir_set)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    didx = [i for i, (t, w) in enumerate(pool) if t == "D"]
    def cval(i):
        w = pool[i][1]; return abs(coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0)))
    sel, theta, selcost = [], [], 0
    err = None
    for step in range(max_ops):
        remaining = [i for i in didx if i not in sel]
        if not remaining: break
        if mode == "static":
            nxt = max(remaining, key=cval)            # cost 0
        else:  # hybrid: coupling shortlist -> gradient on shortlist
            shortlist = sorted(remaining, key=cval, reverse=True)[:K]
            base = [pool[i] for i in sel]; best, bg = shortlist[0], -1.0
            for i in shortlist:
                x = pnp.array(list(theta) + [0.0], requires_grad=True)
                g = float(np.array(qml.grad(energy)(x, base + [pool[i]]), dtype=float)[-1])
                selcost += 1
                if abs(g) > bg: bg, best = abs(g), i
            nxt = best
        sel.append(nxt)
        theta, E, fc = A.opt(energy, [pool[i] for i in sel], list(theta) + [0.0])
        err = abs(E - fci) * 1000
        if err <= CHEM:
            return dict(mol=key, mode=mode, K=K, n_ops=len(sel), err_mHa=round(err, 3), chem=True, sel_cost=selcost)
    return dict(mol=key, mode=mode, K=K, n_ops=len(sel), err_mHa=round(err, 3), chem=False, sel_cost=selcost)

KEYS = sys.argv[1].split(",")
K = int(sys.argv[2]) if len(sys.argv) > 2 else 16
MAXOPS = int(sys.argv[3]) if len(sys.argv) > 3 else 130
rows = []
for key in KEYS:
    for mode in ["static", "hybrid"]:
        t = time.time()
        try:
            r = run(key, mode, K, MAXOPS); r["t"] = round(time.time() - t, 1)
        except Exception as ex:
            r = dict(mol=key, mode=mode, err=str(ex)[:90])
        rows.append(r); print(json.dumps(r), flush=True)
Path(ROOT / "outputs/phase1_20260531_085133/hybrid.json").write_text(json.dumps(rows, indent=2))
st = [r for r in rows if r.get("mode") == "static" and r.get("chem")]
hy = [r for r in rows if r.get("mode") == "hybrid" and r.get("chem")]
def mean(rs, k): return float(np.mean([r[k] for r in rs])) if rs else float("nan")
print(f"\n=== SUMMARY (K={K}): static mean_ops={mean(st,'n_ops'):.1f} (cost 0) | "
      f"hybrid mean_ops={mean(hy,'n_ops'):.1f} cost={mean(hy,'sel_cost'):.0f} "
      f"({len(hy)}/{len([r for r in rows if r.get('mode')=='hybrid'])} chem) ===", flush=True)
print("WROTE hybrid.json", flush=True)
