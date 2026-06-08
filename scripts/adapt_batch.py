#!/usr/bin/env python3
"""Batch ADAPT comparison: run selection strategies over a molecule set and
aggregate (chem-acc rate, mean operators, mean selection-cost, mean time)."""
import sys, json, argparse
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
sys.path.insert(0, str(ROOT/"scripts"))
import adapt_compare as A

ap = argparse.ArgumentParser()
ap.add_argument("--molecules", required=True)
ap.add_argument("--modes", default="gradient,policy,random")
ap.add_argument("--max_ops", type=int, default=40)
ap.add_argument("--ckpt", default=str(ROOT/"outputs/phase1_20260531_085133/seed0/hetero_ppo.pt"))
ap.add_argument("--out", required=True)
a = ap.parse_args()
mols = [m.strip() for m in a.molecules.split(",") if m.strip()]
modes = a.modes.split(",")
rows = []
for mol in mols:
    for mode in modes:
        try:
            if mode == "policy":
                r = A.run_policy(mol, a.ckpt, a.max_ops)
            elif mode == "hybrid":
                r = A.run_hybrid(mol, a.ckpt, K=40, max_ops=a.max_ops)
            else:
                r = A.run(mol, mode, max_ops=a.max_ops)
        except Exception as e:
            r = dict(mol=mol, mode=mode, chem=False, err=str(e)[:80])
        rows.append(r)
        print(json.dumps(r), flush=True)
Path(a.out).write_text(json.dumps(rows, indent=2))
print("\n=== AGGREGATE ===")
for mode in modes:
    rs = [r for r in rows if r.get("mode") == mode and "n_ops" in r]
    ch = [r for r in rs if r.get("chem")]
    if not rs: continue
    def mean(key, src):
        v = [x[key] for x in src if key in x]; return float(np.mean(v)) if v else float("nan")
    print(f"{mode:9s}: chem-acc {len(ch)}/{len(rs)}  mean_ops={mean('n_ops',ch):.1f}  "
          f"mean_sel_cost={mean('sel_cost',ch):.0f}  mean_t={mean('t',ch):.1f}s")
print(f"Wrote {a.out}")
