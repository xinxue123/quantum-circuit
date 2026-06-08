#!/usr/bin/env python3
"""Optimization-efficiency sweep: at a FIXED operator budget, how many terminal-
optimization iterations does each variant need to reach chemical accuracy?
Heterogeneous proposes better starting circuits (lower pre-opt energy), so it
should converge in fewer iterations -> a NISQ-relevant cost advantage.
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "model")); sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = ["x"]
import mol_db
HARD = ["CO", "N2", "CH2O", "C2H4", "CH4O", "C2H6", "CO2"]   # C2H2 needs more ops; handle separately
for m in HARD:
    mol_db.MOL_DB[f"{m}_min"] = {**mol_db.MOL_DB[m], "ae": 4, "ao": 4}
    mol_db.MOLECULE_INFO[f"{m}_min"] = (4, 4)
import run_ablation as ra
from run_ablation import load_agent
from eval_fci import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=int, default=8)
ap.add_argument("--opt_list", default="0,1,2,3,5,10,20")
ap.add_argument("--seed_dir", default=str(ROOT / "outputs/phase1_20260531_085133/seed0"))
ap.add_argument("--out", default=str(ROOT / "outputs/phase1_20260531_085133/opt_eff.json"))
args = ap.parse_args()
opts = [int(x) for x in args.opt_list.split(",")]
mols = [f"{m}_min" for m in HARD]
B = args.budget
out = {}
for variant, hetero in [("hetero", True), ("homo", False)]:
    agent = load_agent(f"{args.seed_dir}/{variant}_ppo.pt", hetero, "cuda:0")
    out[variant] = {}
    ra._BUILD_ENV_MAX_STEPS = B
    for ns in opts:
        res = evaluate(agent, mols, "cuda:0", 1, B, opt_steps=ns, opt_method="BFGS")
        for m in mols:
            if m in res:
                out[variant].setdefault(m, {})[str(ns)] = {
                    "err_mHa": res[m]["err_post_mHa"], "chem_acc": res[m]["chem_acc_post"]}
        nc = sum(1 for m in mols if res.get(m, {}).get("chem_acc_post"))
        avg = np.mean([res[m]["err_post_mHa"] for m in mols if m in res])
        print(f"[{variant}] budget={B} opt_steps={ns:2d}: chem-acc {nc}/{len(mols)}  mean_err={avg:7.2f} mHa", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2))

print("\n=== min optimization-iterations to chemical accuracy (budget={}) ===".format(B))
for m in mols:
    cells = []
    for variant in ("hetero", "homo"):
        ok = [int(k) for k, r in out[variant].get(m, {}).items() if r["chem_acc"]]
        cells.append(f"{variant}={min(ok) if ok else '>'+str(max(opts))}")
    print(f"  {m:10s} " + "  ".join(cells))
print(f"Wrote {args.out}")
