#!/usr/bin/env python3
"""Parallel evaluation driver: runs scripts/eval_fci.py per-molecule across many
processes to saturate the CPU cores (the quantum simulation is CPU-bound and each
molecule is independent). Merges per-molecule JSON into one result file.

Example:
  python scripts/peval.py --hetero_ckpt H.pt --homo_ckpt M.pt \
     --molecules H2O,CH4,NH3,LiH,HF,C2H2 --max_steps 15 --opt_steps 200 \
     --opt_method BFGS --workers 12 --out result.json
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = str(ROOT / "scripts" / "eval_fci.py")


def run_one(mol, args, threads, tmpdir, gpu):
    out = str(Path(tmpdir) / f"{mol}.json")
    cmd = [sys.executable, "-u", EVAL,
           "--molecules", mol, "--device", "cuda:0",
           "--eval_eps", str(args.eval_eps), "--max_steps", str(args.max_steps),
           "--out", out]
    if args.hetero_ckpt:
        cmd += ["--hetero_ckpt", args.hetero_ckpt]
    if args.homo_ckpt:
        cmd += ["--homo_ckpt", args.homo_ckpt]
    if args.opt_steps is not None:
        cmd += ["--opt_steps", str(args.opt_steps)]
    if args.opt_method:
        cmd += ["--opt_method", args.opt_method]
    if getattr(args, "random", False):
        cmd += ["--random"]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = f"{ROOT}/src:{ROOT}/src/model:{ROOT}/scripts:" + env.get("PYTHONPATH", "")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if not Path(out).exists():
        return mol, None, r.stderr[-300:]
    return mol, json.loads(Path(out).read_text()), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hetero_ckpt", default="")
    ap.add_argument("--homo_ckpt", default="")
    ap.add_argument("--molecules", required=True)
    ap.add_argument("--max_steps", type=int, default=15)
    ap.add_argument("--opt_steps", type=int, default=None)
    ap.add_argument("--opt_method", default=None)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--eval_eps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpus", default="0,2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mols = [m.strip() for m in args.molecules.split(",") if m.strip()]
    gpus = [g.strip() for g in args.gpus.split(",")]
    total_cores = os.cpu_count() or 24
    threads = max(1, total_cores // max(1, min(args.workers, len(mols))))

    merged = {"results": {}, "molecules": mols, "chem_acc_mHa": 1.6}
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, m, args, threads, td, gpus[i % len(gpus)])
                for i, m in enumerate(mols)]
        for f in futs:
            mol, payload, err = f.result()
            if payload is None:
                print(f"  [FAIL] {mol}: {err}", flush=True)
                continue
            for variant, md in payload.get("results", {}).items():
                merged["results"].setdefault(variant, {}).update(md)
            print(f"  [done] {mol}", flush=True)
    Path(args.out).write_text(json.dumps(merged, indent=2))
    # also write CSV like eval_fci
    import csv
    with open(Path(args.out).with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "molecule", "reference", "hf", "E_post", "err_post_mHa", "chem_acc_post", "corr_recovery_post"])
        for variant, md in merged["results"].items():
            for mol, r in md.items():
                w.writerow([variant, mol, r["reference"], r["hf_energy"], r["best_post_opt_energy"],
                            r["err_post_mHa"], r["chem_acc_post"], r["corr_recovery_post"]])
    print(f"Wrote {args.out} ({sum(len(v) for v in merged['results'].values())} variant-mol entries)")


if __name__ == "__main__":
    main()
