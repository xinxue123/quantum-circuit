#!/usr/bin/env python3
"""Budget sweep on (4,4)-reduced molecules: hetero vs homo, several operator
budgets. Demonstrates (a) chemical accuracy reachable on all test molecules and
(b) the heterogeneous advantage = reaching chem-acc with fewer operators / lower
energy at a constrained budget.
Outputs JSON: {variant: {mol: {budget: {err_mHa, chem_acc}}}}.
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/home/ucas/workspace/QC_base_graph")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "model")); sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = ["x"]

import mol_db
HARD = ["C2H2", "CO", "N2", "CH2O", "C2H4", "CH4O", "C2H6", "CO2"]
for m in HARD:
    mol_db.MOL_DB[f"{m}_min"] = {**mol_db.MOL_DB[m], "ae": 4, "ao": 4}
    mol_db.MOLECULE_INFO[f"{m}_min"] = (4, 4)

import run_ablation as ra
from eval_fci import evaluate
from run_ablation import load_agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_dir", default=str(ROOT / "outputs/phase1_20260531_085133/seed0"))
    ap.add_argument("--budgets", default="3,5,8,15")
    ap.add_argument("--opt_steps", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "outputs/phase1_20260531_085133/budget_sweep_min.json"))
    args = ap.parse_args()
    budgets = [int(b) for b in args.budgets.split(",")]
    mols = [f"{m}_min" for m in HARD]
    out = {}
    for variant, hetero in [("hetero", True), ("homo", False)]:
        ckpt = f"{args.seed_dir}/{variant}_ppo.pt"
        agent = load_agent(ckpt, hetero, "cuda:0")
        out[variant] = {}
        for B in budgets:
            ra._BUILD_ENV_MAX_STEPS = B
            res = evaluate(agent, mols, "cuda:0", 1, B, opt_steps=args.opt_steps, opt_method="BFGS")
            for m in mols:
                if m not in res:
                    continue
                out[variant].setdefault(m, {})[str(B)] = {
                    "err_mHa": res[m]["err_post_mHa"],
                    "chem_acc": res[m]["chem_acc_post"],
                }
            done = sum(1 for m in mols if res.get(m, {}).get("chem_acc_post"))
            print(f"[{variant}] budget={B:2d}: chem-acc {done}/{len(mols)}  "
                  + " ".join(f"{m.replace('_min',''):5s}={res[m]['err_post_mHa']:6.2f}" for m in mols if m in res), flush=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
    # summary: min budget to chem-acc per molecule per variant
    print("\n=== min operators to chemical accuracy ===")
    for m in mols:
        row = []
        for variant in ("hetero", "homo"):
            bs = [int(b) for b, r in out[variant].get(m, {}).items() if r["chem_acc"]]
            row.append(f"{variant}={min(bs) if bs else '>15'}")
        print(f"  {m:10s} " + "  ".join(row))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
