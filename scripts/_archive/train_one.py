#!/usr/bin/env python3
"""Train ONE (seed, variant) BC->PPO job, no built-in evaluation.

Reuses the exact factories/hyperparameters from scripts/run_ablation.py so the
result is identical to --mode=full minus the slow old-metric eval (we evaluate
separately and reproducibly with scripts/eval_fci.py). This lets us run all
(seed x variant) jobs in parallel across CPU cores.

Outputs into <out_dir>/:
  <variant>_bc.pt, <variant>_bc_history.json,
  <variant>_ppo.pt (best), <variant>_ppo_final.pt, <variant>_ppo_history.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "model"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_ablation as ra  # noqa: E402
from models import Critic  # noqa: E402
from training import BCTrainer, PPOTrainer  # noqa: E402


def seed_all(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variant", choices=["hetero", "homo"], required=True)
    ap.add_argument("--molecules", default="H2,LiH,HF,H2O,NH3,CH4")
    ap.add_argument("--bc_epochs", type=int, default=40)
    ap.add_argument("--ppo_cycles", type=int, default=12)
    ap.add_argument("--bc_lr", type=float, default=3e-4)
    ap.add_argument("--max_steps", type=int, default=15)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", required=True)
    # retraining knobs (energy-reward, unfrozen backbone)
    ap.add_argument("--ppo_reward_mode", default="env",
                    help="env | final_improvement (terminal energy improvement)")
    ap.add_argument("--ppo_lr", type=float, default=5e-5)
    ap.add_argument("--freeze_backbone", default="true",
                    help="true|false: freeze GNN backbone during PPO")
    ap.add_argument("--normalize_rewards", default="false",
                    help="true|false: normalize PPO rewards (rescues tiny sparse energy reward)")
    ap.add_argument("--skip_bc", default="false",
                    help="true to reuse an existing BC checkpoint at --bc_ckpt")
    ap.add_argument("--bc_ckpt", default="")
    ap.add_argument("--traj_dir", default=str(ROOT / "src" / "data" / "trajectories_adapt"))
    args = ap.parse_args()

    seed_all(args.seed)
    ra._BUILD_ENV_MAX_STEPS = args.max_steps
    dev = args.device
    hetero = (args.variant == "hetero")
    mols = [m.strip() for m in args.molecules.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_one] seed={args.seed} variant={args.variant} "
          f"mols={mols} bc_epochs={args.bc_epochs} ppo_cycles={args.ppo_cycles} "
          f"device={dev}", flush=True)

    skip_bc = str(args.skip_bc).lower() == "true"
    freeze = str(args.freeze_backbone).lower() == "true"
    bc_ckpt = out_dir / f"{args.variant}_bc.pt"

    # ── BC ────────────────────────────────────────────────────────────────
    if skip_bc and args.bc_ckpt:
        bc_ckpt = Path(args.bc_ckpt)
        print(f"[train_one] skipping BC, reusing {bc_ckpt}", flush=True)
    else:
        agent = ra.make_agent(hetero).to(dev)
        trainer = BCTrainer(
            agent, Path(args.traj_dir),
            molecules=mols, device=dev, lr=args.bc_lr,
            max_samples_per_mol=2000, max_steps=args.max_steps,
        )
        bc_hist = trainer.train(num_epochs=args.bc_epochs, log_interval=200,
                                save_path=str(bc_ckpt))
        (out_dir / f"{args.variant}_bc_history.json").write_text(json.dumps(bc_hist, indent=2))
        print(f"[train_one] BC done -> {bc_ckpt}", flush=True)

    # ── PPO ───────────────────────────────────────────────────────────────
    agent = ra.load_agent(str(bc_ckpt), hetero, dev)
    critic = Critic(ra.STATE_DIM, ra.HIDDEN_DIM).to(dev)
    ppo_ckpt = out_dir / f"{args.variant}_ppo.pt"
    print(f"[train_one] PPO reward={args.ppo_reward_mode} lr={args.ppo_lr} "
          f"freeze_backbone={freeze} cycles={args.ppo_cycles}", flush=True)
    ppo = PPOTrainer(
        agent, ra.build_env,
        molecules=mols, device=dev, lr=args.ppo_lr, critic=critic,
        max_cycles=args.ppo_cycles, max_steps=args.max_steps,
        eval_interval=999,  # skip slow mid-training eval; we eval externally
        save_path=str(ppo_ckpt),
        ppo_reward_mode=args.ppo_reward_mode,
        freeze_backbone=freeze,
        normalize_rewards=(str(args.normalize_rewards).lower() == "true"),
    )
    ppo_hist = ppo.train()
    (out_dir / f"{args.variant}_ppo_history.json").write_text(
        json.dumps(ppo_hist, indent=2, default=str))
    print(f"[train_one] PPO done -> {ppo_ckpt}", flush=True)


if __name__ == "__main__":
    main()
