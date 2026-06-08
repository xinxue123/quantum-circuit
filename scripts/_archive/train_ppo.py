#!/usr/bin/env python3
"""
PPO Fine-tuning Entry Point

Fine-tunes a BC-pre-trained Agent with PPO on VQE environments.

Usage:
  python scripts/train_ppo.py --mode=hetero \
      --bc_ckpt=outputs/bc/hetero_bc.pt \
      --cycles=50 --device=cuda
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
from training import PPOTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

STATE_DIM  = 2
ACTION_DIM = [2, 1000, 1]
HIDDEN_DIM = 128

TRAIN_MOLECULES = ["H2O", "CH4", "NH3", "LiH", "HF", "C2H2"]


def build_env(mol_name: str):
    """Lazy import so PennyLane is only required when actually used."""
    import numpy as np
    import pennylane as qml
    from pennylane import qchem

    mol_db = {
        "H2":   {"symbols":["H","H"],      "coords":[[0,0,-0.37],[0,0,0.37]],  "ae":2,"ao":2},
        "LiH":  {"symbols":["Li","H"],     "coords":[[0,0,-0.8],[0,0,0.8]],    "ae":2,"ao":4},
        "H2O":  {"symbols":["O","H","H"],  "coords":[[0,0,0.12],[0.76,0,-0.47],[-0.76,0,-0.47]], "ae":4,"ao":4},
        "CH4":  {"symbols":["C","H","H","H","H"],"coords":[[0,0,0],[0.63,0.63,0.63],[0.63,-0.63,-0.63],[-0.63,0.63,-0.63],[-0.63,-0.63,0.63]],"ae":4,"ao":4},
        "NH3":  {"symbols":["N","H","H","H"],"coords":[[0,0,0.12],[0,0.94,-0.28],[0.81,-0.47,-0.28],[-0.81,-0.47,-0.28]],"ae":4,"ao":4},
        "HF":   {"symbols":["H","F"],      "coords":[[0,0,-0.45],[0,0,0.45]],  "ae":4,"ao":4},
        "C2H2": {"symbols":["C","C","H","H"],"coords":[[0,0,0.6],[0,0,-0.6],[0,0,1.24],[0,0,-1.24]],"ae":6,"ao":6},
    }

    cfg = mol_db.get(mol_name)
    if cfg is None:
        raise ValueError(f"Unknown molecule: {mol_name}")

    coords = np.array(cfg["coords"], dtype=float)
    H, nq  = qchem.molecular_hamiltonian(
        cfg["symbols"], coords,
        active_electrons=cfg["ae"], active_orbitals=cfg["ao"],
        basis="sto-3g"
    )

    from gym_env_adapt import VQEAnsatzEnv
    env = VQEAnsatzEnv(H, nq, max_steps=15)
    env.set_parameters(H, nq, {"energy_U0":[0.0], "formula":mol_name},
                       cfg["ae"], cfg["ao"])
    env.set_symbols(mol_name)
    return env


def main():
    parser = argparse.ArgumentParser(description="PPO Fine-tuning")
    parser.add_argument("--mode",     default="hetero", choices=["hetero","homo"])
    parser.add_argument("--bc_ckpt",  required=True)
    parser.add_argument("--cycles",   type=int, default=50)
    parser.add_argument("--device",   default="cpu")
    parser.add_argument("--lr",       default="5e-5")
    parser.add_argument("--out_dir",  default=str(ROOT/"outputs"/"ppo"))
    parser.add_argument("--molecules", default="")
    args = parser.parse_args()

    hetero = (args.mode == "hetero")
    agent  = Agent(STATE_DIM, ACTION_DIM, HIDDEN_DIM, hetero_mode=hetero)

    import torch
    ckpt  = torch.load(args.bc_ckpt, map_location="cpu", weights_only=False)
    state = {k.removeprefix("agent."): v for k, v in ckpt.items()
             if not k.startswith("value.")}
    agent.load_state_dict(state, strict=False)
    logger.info(f"Loaded BC checkpoint: {args.bc_ckpt}")

    mols = (
        [m.strip() for m in args.molecules.split(",") if m.strip()]
        if args.molecules else TRAIN_MOLECULES
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = str(out_dir / f"{args.mode}_ppo.pt")

    ppo = PPOTrainer(
        agent, build_env, mols,
        device=args.device,
        lr=float(args.lr),
        max_cycles=args.cycles,
        max_steps=15,
        eval_interval=5,
        save_path=save_path,
    )
    history = ppo.train()

    hist_path = out_dir / f"{args.mode}_ppo_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2, default=str)
    logger.info(f"Done. History → {hist_path}")


if __name__ == "__main__":
    main()
