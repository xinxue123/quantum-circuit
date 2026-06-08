#!/usr/bin/env python3
"""
Ablation Experiment: Heterogeneous vs Homogeneous GNN

Stages:
  1. Generate ADAPT-VQE trajectories (if not already present)
  2. BC pre-training  — hetero agent  (HeteroGNN)
  3. BC pre-training  — homo agent    (HomoGNN, ablation)
  4. PPO fine-tuning  — both agents
  5. Evaluation on in-distribution + OOD molecules
  6. Comparison table & JSON report

Usage (from repo root):
  python scripts/run_ablation.py --mode=full --bc_epochs=20 --ppo_cycles=30
  python scripts/run_ablation.py --mode=eval_only --hetero_ckpt=... --homo_ckpt=...
  python scripts/run_ablation.py --mode=bc_only   --bc_epochs=20
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

# ── path setup: make src importable ────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
SRC  = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "model"))   # backward-compat with old modules

from models import Agent, Critic
from training import BCTrainer, PPOTrainer
from training.bc_trainer import precompute_mol_graph

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Molecule sets
# ---------------------------------------------------------------------------

TRAIN_MOLECULES = [
    "H2O", "CH4", "NH3", "LiH", "HF",
    "C2H2", "CH2O", "CO", "N2", "H2",
    "C2H4", "CO2", "CH4O",
]

OOD_MOLECULES = [
    "C2H6", "CH3OH", "CH3F", "HCl", "H2S", "PH3", "CH3Cl",
    "O3", "HCOOH", "H2CO", "C2H2_6e", "CH4_10e", "H2O_10e", "HF_10e",
]

ALL_EVAL_MOLECULES = TRAIN_MOLECULES[:6] + OOD_MOLECULES   # quick subset

# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

STATE_DIM  = 2
ACTION_DIM = [2, 1000, 1]   # gate_types=2 (Single/Double), max_edges=1000, angle=1
HIDDEN_DIM = 128


def make_agent(hetero_mode: bool) -> Agent:
    return Agent(STATE_DIM, ACTION_DIM, HIDDEN_DIM, hetero_mode=hetero_mode)


def load_agent(path: str, hetero_mode: bool, device: str) -> Agent:
    agent = make_agent(hetero_mode)
    ckpt_raw = torch.load(path, map_location="cpu", weights_only=False)
    # Handle both plain state_dict and {agent, critic} checkpoint formats
    ckpt = ckpt_raw.get('agent', ckpt_raw) if isinstance(ckpt_raw, dict) and 'agent' in ckpt_raw else ckpt_raw
    # strip prefixes if needed
    state = {}
    for k, v in ckpt.items():
        k2 = k.removeprefix("agent.")
        if not k2.startswith("value."):
            state[k2] = v
    ms = agent.load_state_dict(state, strict=False)
    logger.info(
        f"Loaded {path}  missing={len(ms.missing_keys)}  "
        f"unexpected={len(ms.unexpected_keys)}"
    )
    return agent.to(device)


# ---------------------------------------------------------------------------
# Environment factory (lazy import to avoid PennyLane at import time)
# ---------------------------------------------------------------------------

_BUILD_ENV_MAX_STEPS = 15  # overridden by --max_steps arg at runtime

def build_env(mol_name: str):
    """Build VQEAnsatzEnv for the given molecule (requires PennyLane)."""
    import pennylane as qml
    from pennylane import qchem

    import mol_db as _mdb
    cfg = _mdb.MOL_DB.get(mol_name)
    if cfg is None:
        raise ValueError(f"Unknown molecule: {mol_name}")
    H, nq = _mdb.build_hamiltonian(mol_name)

    # import VQE env from old model module
    from gym_env_adapt import VQEAnsatzEnv
    env = VQEAnsatzEnv(H, nq, max_steps=_BUILD_ENV_MAX_STEPS)
    env.set_parameters(H, nq, {"energy_U0": [0.0], "formula": mol_name},
                       cfg["ae"], cfg["ao"])
    env.set_symbols(mol_name)
    return env


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_agent(agent: nn.Module, molecules: List[str],
                   device: str, n_eps: int = 3, max_steps: int = 25) -> Dict:
    agent.eval()
    dev = torch.device(device)
    results = {}

    for mol in molecules:
        try:
            env = build_env(mol)
            env.is_eval = True
        except Exception as e:
            logger.warning(f"  [skip] {mol}: {e}")
            continue

        ep_rewards, ep_improvements = [], []

        # Use Hamiltonian graph (matching BC training features)
        ham_graph = precompute_mol_graph(mol)
        if ham_graph is not None:
            ham_graph = ham_graph.to(dev)

        for _ in range(n_eps):
            reset_out = env.reset()
            state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
            obs   = reset_out[1] if isinstance(reset_out, tuple) else {}
            hidden = None
            total_r = 0.0
            done    = False
            used_edges = set()

            for _ in range(max_steps):
                if done:
                    break
                state_t = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(dev)
                qstate  = {
                    "graph":     ham_graph,
                    "gate_idx":  torch.zeros(1,1,dtype=torch.long,device=dev),
                    "qubit_idx": torch.zeros(1,1,1,dtype=torch.float,device=dev),
                    "phi":       torch.zeros(1,1,1,dtype=torch.float,device=dev),
                }
                with torch.no_grad():
                    go, qo, ao, _, _, hidden = agent(state_t, hidden, qstate)

                gate_a = go["gate_logits"][0,0].argmax().item()  # greedy at eval
                _ql = qo["qubit_logits"][0,0].clone()
                for _u in used_edges: _ql[_u] = -1e9
                edge_a = int(_ql.argmax())  # ADAPT-style distinct-operator masking
                used_edges.add(edge_a)
                phi_a  = ao["mu"][0,0,0].item()

                try:
                    state, reward, done, obs = env.step((gate_a, edge_a, [phi_a]))
                    if not isinstance(obs, dict):
                        obs = {}
                    total_r += float(np.asarray(reward).flat[0])
                except Exception as _step_err:
                    logger.debug(f'    step error ({mol}): {_step_err}')
                    done = True

            ep_rewards.append(total_r)
            basic_e = getattr(env, "basic_energy", 0.0)
            final_e = getattr(env, "energy",       0.0)
            ep_improvements.append(float(basic_e - final_e))

        results[mol] = {
            "mean_reward":      float(np.mean(ep_rewards)),
            "mean_improvement": float(np.mean(ep_improvements)),
            "success_rate":     float(np.mean([i > 0.01 for i in ep_improvements])),
        }
        r = results[mol]
        logger.info(
            f"  {mol:10s}  reward={r['mean_reward']:7.4f}  "
            f"ΔE={r['mean_improvement']:.4f}  success={r['success_rate']:.2f}"
        )

    return results


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def print_comparison(results: Dict[str, Dict]) -> List[str]:
    lines = []
    header = (f"{'Molecule':<12}{'hetero_reward':>14}{'homo_reward':>14}"
              f"{'hetero_success':>16}{'homo_success':>14}")
    sep    = "-" * len(header)
    lines  += [header, sep]
    print(header); print(sep)

    all_mols = set()
    for r in results.values():
        all_mols |= set(r.keys())

    for mol in sorted(all_mols):
        hr   = results.get("hetero", {}).get(mol, {}).get("mean_reward", float("nan"))
        hmr  = results.get("homo",   {}).get(mol, {}).get("mean_reward", float("nan"))
        hs   = results.get("hetero", {}).get(mol, {}).get("success_rate", float("nan"))
        hms  = results.get("homo",   {}).get(mol, {}).get("success_rate", float("nan"))
        line = f"{mol:<12}{hr:>14.4f}{hmr:>14.4f}{hs:>16.2f}{hms:>14.2f}"
        lines.append(line); print(line)

    # OOD improvement
    ood_lines = ["", "OOD Generalization (hetero - homo):"]
    for mol in OOD_MOLECULES:
        hr  = results.get("hetero",{}).get(mol,{}).get("mean_reward", float("nan"))
        hmr = results.get("homo",  {}).get(mol,{}).get("mean_reward", float("nan"))
        hs  = results.get("hetero",{}).get(mol,{}).get("success_rate", float("nan"))
        hms = results.get("homo",  {}).get(mol,{}).get("success_rate", float("nan"))
        line = (f"  {mol}: Δreward={hr-hmr:+.4f}  "
                f"Δsuccess={hs-hms:+.2f}")
        ood_lines.append(line); print(line)

    lines += ood_lines
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Hetero vs Homo GNN ablation")
    parser.add_argument("--mode", default="full",
                        choices=["full","bc_only","ppo_only","eval_only"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bc_epochs",  type=int, default=20)
    parser.add_argument("--ppo_cycles", type=int, default=30)
    parser.add_argument("--eval_eps",   type=int, default=3)
    parser.add_argument("--traj_dir",   default=str(SRC/"data"/"trajectories_adapt"))
    parser.add_argument("--out_dir",    default=str(ROOT/"outputs"))
    parser.add_argument("--hetero_ckpt", default="")
    parser.add_argument("--homo_ckpt",   default="")
    parser.add_argument("--molecules",   default="",
                        help="Comma-separated train molecule list (blank=default)")
    parser.add_argument("--bc_lr",      type=float, default=3e-4,
                        help="BC learning rate")
    parser.add_argument("--max_steps",  type=int, default=15,
                        help="Episode horizon / trajectory length")
    args = parser.parse_args()

    ts      = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args.out_dir) / f"ablation_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output dir: {out_dir}")

    dev = args.device
    traj_dir = Path(args.traj_dir)
    global _BUILD_ENV_MAX_STEPS
    _BUILD_ENV_MAX_STEPS = args.max_steps
    train_mols = (
        [m.strip() for m in args.molecules.split(",") if m.strip()]
        or TRAIN_MOLECULES
    )

    results: Dict[str, Dict] = {}

    # ── BC training ────────────────────────────────────────────────────────
    if args.mode in ("full", "bc_only"):
        for mode_name, hetero in [("hetero", True), ("homo", False)]:
            logger.info(f"\n{'='*60}")
            logger.info(f"BC Training: {mode_name} (hetero_mode={hetero})")
            logger.info(f"{'='*60}")

            agent = make_agent(hetero).to(dev)
            ckpt_path = str(out_dir / f"{mode_name}_bc.pt")

            trainer = BCTrainer(
                agent, traj_dir,
                molecules=train_mols,
                device=dev,
                lr=args.bc_lr,
                max_samples_per_mol=2000,
                max_steps=args.max_steps,
            )
            history = trainer.train(
                num_epochs=args.bc_epochs,
                log_interval=200,
                save_path=ckpt_path,
            )

            hist_path = out_dir / f"{mode_name}_bc_history.json"
            with open(hist_path, "w") as f:
                json.dump(history, f, indent=2)
            logger.info(f"BC history saved → {hist_path}")

    # ── PPO fine-tuning ────────────────────────────────────────────────────
    if args.mode in ("full", "ppo_only"):
        for mode_name, hetero in [("hetero", True), ("homo", False)]:
            bc_ckpt = out_dir / f"{mode_name}_bc.pt"
            if not bc_ckpt.exists():
                # try user-provided
                alt = args.hetero_ckpt if hetero else args.homo_ckpt
                bc_ckpt = Path(alt) if alt else None

            if bc_ckpt is None or not bc_ckpt.exists():
                logger.warning(f"No BC checkpoint for {mode_name}, skipping PPO")
                continue

            logger.info(f"\n{'='*60}")
            logger.info(f"PPO Fine-tuning: {mode_name}")
            logger.info(f"{'='*60}")

            agent = load_agent(str(bc_ckpt), hetero, dev)
            ppo_ckpt = str(out_dir / f"{mode_name}_ppo.pt")

            from models import Critic as _CriticCls
            critic = _CriticCls(STATE_DIM, HIDDEN_DIM).to(dev)
            ppo = PPOTrainer(
                agent, build_env,
                molecules=train_mols,  # all training molecules
                device=dev, lr=5e-5,
                critic=critic,
                max_cycles=args.ppo_cycles,
                max_steps=args.max_steps,
                eval_interval=5,
                save_path=ppo_ckpt,
            )
            ppo_hist = ppo.train()
            hist_path = out_dir / f"{mode_name}_ppo_history.json"
            with open(hist_path, "w") as f:
                json.dump(ppo_hist, f, indent=2, default=str)
            logger.info(f"PPO history saved → {hist_path}")

    # ── Evaluation ─────────────────────────────────────────────────────────
    if args.mode in ("full", "eval_only", "bc_only"):
        logger.info(f"\n{'='*60}\nEvaluation\n{'='*60}")

        for mode_name, hetero in [("hetero", True), ("homo", False)]:
            # prefer PPO ckpt, fall back to BC, then user-provided
            ckpt = (out_dir / f"{mode_name}_ppo.pt"
                    if (out_dir / f"{mode_name}_ppo.pt").exists()
                    else out_dir / f"{mode_name}_bc.pt")

            if not ckpt.exists():
                alt = args.hetero_ckpt if hetero else args.homo_ckpt
                ckpt = Path(alt) if alt else None

            if ckpt is None or not ckpt.exists():
                logger.warning(f"  No checkpoint for {mode_name}, skipping eval")
                continue

            agent = load_agent(str(ckpt), hetero, dev)
            logger.info(f"\n[{mode_name}] Evaluating …")
            eval_mols = (train_mols + OOD_MOLECULES) if train_mols else ALL_EVAL_MOLECULES
            results[mode_name] = evaluate_agent(
                agent, eval_mols, dev, args.eval_eps,
                max_steps=args.max_steps
            )

    # ── Comparison ─────────────────────────────────────────────────────────
    if len(results) >= 2:
        logger.info(f"\n{'='*60}\nAblation Summary\n{'='*60}")
        lines = print_comparison(results)

        cmp_path = out_dir / "comparison.txt"
        with open(cmp_path, "w") as f:
            f.write("\n".join(lines))
        logger.info(f"Comparison saved → {cmp_path}")

    # full JSON
    full_path = out_dir / "full_results.json"
    with open(full_path, "w") as f:
        json.dump({
            "results": results,
            "config":  vars(args),
            "train_molecules": train_mols,
            "ood_molecules":   OOD_MOLECULES,
        }, f, indent=2, default=str)
    logger.info(f"Full results → {full_path}")
    logger.info(f"\nDone. All outputs in {out_dir}")


if __name__ == "__main__":
    main()
