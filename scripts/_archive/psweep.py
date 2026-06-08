#!/usr/bin/env python3
"""Parallel hetero-vs-homo sweep over (4,4) test molecules, using scripts/peval.py
(molecule-level parallelism) as the eval engine. Two modes:
  budget : vary operator budget (max_steps), opt_steps fixed -> min ops to chem-acc
  opt    : fix max_steps, vary terminal-opt iterations (opt_steps) -> min opt-iters to chem-acc
Aggregates over seeds and writes a summary JSON/CSV.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PEVAL = str(ROOT / "scripts" / "peval.py")


def run_peval(seed_dir, mols, max_steps, opt_steps, out, workers):
    cmd = [sys.executable, "-u", PEVAL,
           "--hetero_ckpt", f"{seed_dir}/hetero_ppo.pt",
           "--homo_ckpt", f"{seed_dir}/homo_ppo.pt",
           "--molecules", ",".join(mols), "--max_steps", str(max_steps),
           "--opt_steps", str(opt_steps), "--opt_method", "BFGS",
           "--workers", str(workers), "--out", out]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT}/src:{ROOT}/src/model:{ROOT}/scripts:" + env.get("PYTHONPATH", "")
    subprocess.run(cmd, env=env, check=False)
    return json.loads(Path(out).read_text())["results"] if Path(out).exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["budget", "opt"], required=True)
    ap.add_argument("--base", default=str(ROOT / "outputs/phase1_20260531_085133"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--molecules", default="CO_min,N2_min,CH2O_min,C2H4_min,CH4O_min,C2H6_min,CO2_min,C2H2_min")
    ap.add_argument("--values", default="3,5,8,15,25")
    ap.add_argument("--fixed_steps", type=int, default=10)   # for opt mode (operator budget)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    base = Path(args.base)
    seeds = [s.strip() for s in args.seeds.split(",")]
    mols = [m.strip() for m in args.molecules.split(",")]
    values = [int(v) for v in args.values.split(",")]
    sweepdir = base / f"sweep_{args.mode}_min"
    sweepdir.mkdir(parents=True, exist_ok=True)

    # results[variant][mol][value] = list over seeds of err_mHa, chem flags
    R = {v: {m: {} for m in mols} for v in ("hetero", "homo")}
    for seed in seeds:
        sd = str(base / f"seed{seed}")
        for val in values:
            ms = val if args.mode == "budget" else args.fixed_steps
            os_ = 200 if args.mode == "budget" else val
            out = str(sweepdir / f"s{seed}_v{val}.json")
            res = run_peval(sd, mols, ms, os_, out, args.workers)
            for variant in ("hetero", "homo"):
                for m in mols:
                    r = res.get(variant, {}).get(m)
                    if r is None:
                        continue
                    R[variant][m].setdefault(val, []).append(
                        (r["err_post_mHa"], bool(r["chem_acc_post"])))
            hc = sum(1 for m in mols if all(res.get("hetero", {}).get(m, {}).get("chem_acc_post", False) for _ in [0]))
            print(f"[{args.mode} seed{seed} val={val}] done", flush=True)

    # summary: per molecule, min value where chem-acc holds in ALL seeds, per variant
    summary = {}
    print(f"\n=== {args.mode}: min value to chem-acc (ALL seeds) ===")
    for m in mols:
        summary[m] = {}
        cells = []
        for variant in ("hetero", "homo"):
            best = None
            for val in sorted(values):
                lst = R[variant][m].get(val, [])
                if lst and all(c for _, c in lst):
                    best = val
                    break
            summary[m][variant] = best
            cells.append(f"{variant}={best if best is not None else '>'+str(max(values))}")
        print(f"  {m:10s} " + "  ".join(cells))
    (sweepdir / "summary.json").write_text(json.dumps(
        {"mode": args.mode, "values": values, "summary": summary,
         "raw": {v: {m: {str(k): R[v][m][k] for k in R[v][m]} for m in mols} for v in R}}, indent=2))
    # head-to-head tally
    h_better = sum(1 for m in mols if summary[m]["hetero"] and summary[m]["homo"] and summary[m]["hetero"] < summary[m]["homo"])
    o_better = sum(1 for m in mols if summary[m]["hetero"] and summary[m]["homo"] and summary[m]["homo"] < summary[m]["hetero"])
    print(f"\nhetero strictly better on {h_better}/{len(mols)}; homo better on {o_better}/{len(mols)}")
    print(f"Wrote {sweepdir}/summary.json")


if __name__ == "__main__":
    main()
