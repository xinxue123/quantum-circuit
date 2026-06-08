#!/usr/bin/env python3
"""
BC Pre-training Entry Point

Trains an Agent with behavioral cloning from ADAPT-VQE trajectories.

Usage:
  python scripts/train_bc.py --mode=hetero --epochs=20
  python scripts/train_bc.py --mode=homo   --epochs=20
  python scripts/train_bc.py --mode=both   --epochs=20
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC  = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "model"))

from models import Agent
from training import BCTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

STATE_DIM  = 2
ACTION_DIM = [2, 1000, 1]
HIDDEN_DIM = 128

TRAIN_MOLECULES = [
    "H2O", "CH4", "NH3", "LiH", "HF",
    "C2H2", "CH2O", "CO", "N2", "H2",
    "C2H4", "CO2", "NO", "O2",
]


def train_one(mode_name: str, hetero_mode: bool, args):
    logger.info(f"\n{'='*60}")
    logger.info(f"BC Training: {mode_name} (hetero_mode={hetero_mode})")
    logger.info(f"{'='*60}")

    agent     = Agent(STATE_DIM, ACTION_DIM, HIDDEN_DIM, hetero_mode=hetero_mode)
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = str(out_dir / f"{mode_name}_bc.pt")

    mols = (
        [m.strip() for m in args.molecules.split(",") if m.strip()]
        if args.molecules else TRAIN_MOLECULES
    )

    trainer = BCTrainer(
        agent,
        traj_dir=args.traj_dir,
        molecules=mols,
        device=args.device,
        lr=float(args.lr),
        max_samples_per_mol=args.max_samples,
    )

    history = trainer.train(
        num_epochs=args.epochs,
        log_interval=100,
        save_path=save_path,
    )

    hist_path = out_dir / f"{mode_name}_bc_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"History → {hist_path}")
    return history


def main():
    parser = argparse.ArgumentParser(description="BC Pre-training")
    parser.add_argument("--mode",     default="both",   choices=["hetero","homo","both"])
    parser.add_argument("--epochs",   type=int, default=20)
    parser.add_argument("--device",   default="cpu")
    parser.add_argument("--lr",       default="3e-4")
    parser.add_argument("--traj_dir", default=str(SRC/"data"/"trajectories_adapt"))
    parser.add_argument("--out_dir",  default=str(ROOT/"outputs"/"bc"))
    parser.add_argument("--molecules", default="")
    parser.add_argument("--max_samples", type=int, default=2000)
    args = parser.parse_args()

    configs = []
    if args.mode in ("hetero", "both"):
        configs.append(("hetero", True))
    if args.mode in ("homo", "both"):
        configs.append(("homo", False))

    for name, hetero in configs:
        train_one(name, hetero, args)

    logger.info("BC training complete.")


if __name__ == "__main__":
    main()
