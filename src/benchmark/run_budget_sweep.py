#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "src" / "benchmark" / "run_bc_ppo_benchmark.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run benchmark across multiple eval optimizer budgets")
    parser.add_argument("--budgets", default="0,20,50,500", help="Comma-separated final_opt_steps_eval values")
    parser.add_argument("--out_dir", default=str(ROOT / "outputs" / "budget_sweep"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("benchmark_args", nargs=argparse.REMAINDER, help="Arguments passed through to run_bc_ppo_benchmark.py")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    passthrough = list(args.benchmark_args)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    manifest = []
    for budget in budgets:
        budget_dir = out_root / f"eval_budget_{budget}"
        budget_dir.mkdir(parents=True, exist_ok=True)
        before = set(budget_dir.glob("benchmark_*"))
        cmd = [
            args.python,
            str(SCRIPT),
            *passthrough,
            "--final_opt_steps_eval",
            str(budget),
            "--out_dir",
            str(budget_dir),
        ]
        print("[budget-sweep] running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(ROOT))
        after = set(budget_dir.glob("benchmark_*"))
        created = sorted(after - before, key=lambda p: p.stat().st_mtime)
        latest = created[-1] if created else max(after, key=lambda p: p.stat().st_mtime)
        manifest.append({
            "budget": budget,
            "output_dir": str(latest),
            "benchmark_results": str(latest / "benchmark_results.json"),
        })
        (out_root / "budget_sweep_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
