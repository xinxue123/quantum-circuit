#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
GENERATOR = SRC / "model" / "generate_adapt_trajectories.py"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from benchmark.dataset_splits import get_protocol


def _molecules_from_args(protocol: str | None, molecules: str | None) -> List[str]:
    if molecules and molecules.strip().lower() != "none":
        if molecules.strip().lower() == "all":
            return ["all"]
        return [m.strip() for m in molecules.split(",") if m.strip()]
    if not protocol:
        raise ValueError("Either --protocol or --molecules must be provided")
    p = get_protocol(protocol)
    return list(p.train)


def collect_with_adapt_generator(args: argparse.Namespace) -> Dict[str, object]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw_expert_runs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = out_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    molecules = _molecules_from_args(args.protocol, args.molecules)
    molecule_arg = "all" if molecules == ["all"] else ",".join(molecules)

    cmd = [
        sys.executable,
        str(GENERATOR),
        "--molecules",
        molecule_arg,
        "--n-trajs",
        str(args.n_trajs),
        "--max-steps",
        str(args.max_steps),
        "--seed",
        str(args.seed),
        "--output-dir",
        str(raw_dir),
        "--pool-screening-steps",
        str(args.pool_screening_steps),
        "--vqe-optimize-steps",
        str(args.vqe_optimize_steps),
        "--screening-lr",
        str(args.screening_lr),
        "--vqe-lr",
        str(args.vqe_lr),
    ]

    manifest = {
        "source": "offline_adapt_vqe",
        "uses_ppo_rollouts": False,
        "protocol": args.protocol,
        "molecules": molecules,
        "raw_dir": str(raw_dir),
        "command": cmd,
        "config": {
            "n_trajs": args.n_trajs,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "pool_screening_steps": args.pool_screening_steps,
            "vqe_optimize_steps": args.vqe_optimize_steps,
            "screening_lr": args.screening_lr,
            "vqe_lr": args.vqe_lr,
        },
    }
    (metadata_dir / "collect_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    if args.dry_run:
        print(json.dumps({"dry_run": True, "manifest": manifest}, indent=2, sort_keys=True))
        return manifest

    print("[collect] running:", " ".join(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    (metadata_dir / "collect_stdout.log").write_text(completed.stdout)
    (metadata_dir / "collect_stderr.log").write_text(completed.stderr)
    manifest["returncode"] = completed.returncode
    manifest["generated_files"] = sorted(str(p) for p in raw_dir.glob("*_adapt.json"))
    (metadata_dir / "collect_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if completed.returncode != 0:
        raise RuntimeError(f"offline expert collection failed with return code {completed.returncode}; see {metadata_dir}")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect non-PPO offline expert trajectories for generic BC pretraining")
    parser.add_argument("--protocol", default="paper_small", help="Dataset protocol; train molecules are collected")
    parser.add_argument("--molecules", default=None, help="Override molecule list, comma-separated or 'all'")
    parser.add_argument("--out_dir", default=str(SRC / "data" / "trajectories_curated"))
    parser.add_argument("--n-trajs", dest="n_trajs", type=int, default=30)
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool-screening-steps", dest="pool_screening_steps", type=int, default=30)
    parser.add_argument("--vqe-optimize-steps", dest="vqe_optimize_steps", type=int, default=200)
    parser.add_argument("--screening-lr", dest="screening_lr", type=float, default=0.05)
    parser.add_argument("--vqe-lr", dest="vqe_lr", type=float, default=0.05)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    collect_with_adapt_generator(args)


if __name__ == "__main__":
    main()
