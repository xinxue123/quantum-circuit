#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SRC / "model") not in sys.path:
    sys.path.insert(0, str(SRC / "model"))

from benchmark.dataset_splits import (
    canonicalize_molecule_name,
    get_protocols,
    protocol_summary,
)
from benchmark.reference_energies import get_reference_energy
from training.bc_trainer import precompute_mol_graph
from training.state_features import (
    STATE_DIM,
    TOTAL_STATE_DIM,
    GRAPH_DYN_DIM,
    build_online_state_features,
    append_graph_dynamics,
    append_graph_dynamics_from_graph,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ACTION_DIM = [2, 1000, 1]
HIDDEN_DIM = 128
_BUILD_ENV_MAX_STEPS = 15
_BUILD_ENV_FINAL_OPT_STEPS_TRAIN = None
_BUILD_ENV_FINAL_OPT_STEPS_EVAL = None
_BUILD_ENV_FINAL_OPT_METHOD_TRAIN = None
_BUILD_ENV_FINAL_OPT_METHOD_EVAL = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def make_agent(hetero_mode: bool):
    from models import Agent

    return Agent(TOTAL_STATE_DIM, ACTION_DIM, HIDDEN_DIM, hetero_mode=hetero_mode)


def load_agent(path: str | Path, hetero_mode: bool, device: str) -> Agent:
    agent = make_agent(hetero_mode)
    ckpt_raw = torch.load(path, map_location="cpu", weights_only=False)
    ckpt = ckpt_raw.get("agent", ckpt_raw) if isinstance(ckpt_raw, dict) and "agent" in ckpt_raw else ckpt_raw
    state = {}
    for key, value in ckpt.items():
        key2 = key.removeprefix("agent.")
        if not key2.startswith("value."):
            state[key2] = value
    missing = agent.load_state_dict(state, strict=False)
    logger.info(
        "Loaded %s missing=%d unexpected=%d",
        path,
        len(missing.missing_keys),
        len(missing.unexpected_keys),
    )
    return agent.to(device)


def build_env(mol_name: str):
    from mol_db import MOL_DB, build_hamiltonian
    from gym_env_adapt import VQEAnsatzEnv

    cfg = MOL_DB.get(mol_name)
    if cfg is None:
        raise ValueError(f"Unknown molecule: {mol_name}")
    hamiltonian, nq = build_hamiltonian(mol_name)
    env = VQEAnsatzEnv(hamiltonian, nq, max_steps=_BUILD_ENV_MAX_STEPS)
    if _BUILD_ENV_FINAL_OPT_STEPS_TRAIN is not None:
        env.final_opt_steps_train = int(_BUILD_ENV_FINAL_OPT_STEPS_TRAIN)
    if _BUILD_ENV_FINAL_OPT_STEPS_EVAL is not None:
        env.final_opt_steps_eval = int(_BUILD_ENV_FINAL_OPT_STEPS_EVAL)
    if _BUILD_ENV_FINAL_OPT_METHOD_TRAIN is not None:
        env.final_opt_method_train = str(_BUILD_ENV_FINAL_OPT_METHOD_TRAIN)
    if _BUILD_ENV_FINAL_OPT_METHOD_EVAL is not None:
        env.final_opt_method_eval = str(_BUILD_ENV_FINAL_OPT_METHOD_EVAL)
    env.set_parameters(
        hamiltonian,
        nq,
        {"energy_U0": [0.0], "formula": mol_name},
        cfg["ae"],
        cfg["ao"],
    )
    env.set_symbols(mol_name)
    return env


def prepare_shared_ham_graphs(molecules: Iterable[str]) -> Dict[str, object]:
    from training.bc_trainer import precompute_mol_graph

    shared: Dict[str, object] = {}
    for mol in dict.fromkeys(canonicalize_molecule_name(m) for m in molecules):
        graph = precompute_mol_graph(mol)
        if graph is not None:
            shared[mol] = graph
    return shared


def _edge_index_to_wires_from_graph(graph, idx: int):
    idx = int(idx)
    edge_store = graph["occ_pair", "to", "virt_pair"]
    ham_wires = getattr(edge_store, "wires", None)
    if ham_wires is not None:
        if idx < 0 or idx >= len(ham_wires):
            return None
        return tuple(int(x) for x in ham_wires[idx])
    ei = edge_store.edge_index
    if idx < 0 or idx >= int(ei.shape[1]):
        return None
    s = int(ei[0, idx].item())
    d = int(ei[1, idx].item())
    occ = tuple(int(x) for x in graph["occ_pair"].pairs[s].detach().cpu().tolist())
    virt = tuple(int(x) for x in graph["virt_pair"].pairs[d].detach().cpu().tolist())
    return occ + virt


def _edge_index_to_wires_from_env(env, idx: int):
    ei = env.graph_template["occ_pair", "to", "virt_pair"].edge_index
    idx = int(idx)
    if idx < 0 or idx >= int(ei.shape[1]):
        return None
    s = env.reverse_mappings["occ_pair"][int(ei[0, idx].item())][1]
    d = env.reverse_mappings["virt_pair"][int(ei[1, idx].item())][1]
    return tuple(s) + tuple(d)


def build_agent_to_env_edge_map(agent_graph, env) -> Dict[int, int]:
    """Map agent/precompute graph edge indices to env.graph_template indices.

    BC labels and agent logits are indexed in precompute_mol_graph order, while
    VQEAnsatzEnv.step(edge_idx) interprets indices in env.graph_template order.
    These orders differ for most molecules (C2H2: 56/57 mismatches), so eval/PPO
    must translate before stepping the environment.
    """
    if agent_graph is None or not hasattr(env, "graph_template"):
        return {}
    env_by_wires = {}
    n_env = int(env.graph_template["occ_pair", "to", "virt_pair"].edge_index.shape[1])
    for j in range(n_env):
        w = _edge_index_to_wires_from_env(env, j)
        if w is not None:
            env_by_wires[w] = j
    mapping = {}
    n_agent = int(agent_graph["occ_pair", "to", "virt_pair"].edge_index.shape[1])
    for i in range(n_agent):
        w = _edge_index_to_wires_from_graph(agent_graph, i)
        if w in env_by_wires:
            mapping[i] = env_by_wires[w]
    return mapping


def evaluate_agent(
    agent: torch.nn.Module,
    molecules: Iterable[str],
    device: str,
    n_eps: int,
    max_steps: int,
    shared_ham_graphs: Optional[Dict[str, object]] = None,
    rerank_topk: int = 1,
    rerank_method: str = "none",
) -> Dict[str, Dict[str, float]]:
    agent.eval()
    dev = torch.device(device)
    results: Dict[str, Dict[str, float]] = {}
    device_graph_cache: Dict[str, object] = {}

    for mol in molecules:
        mol = canonicalize_molecule_name(mol)
        try:
            env = build_env(mol)
            env.is_eval = True
        except Exception as exc:
            logger.warning("[eval skip] %s: %s", mol, exc)
            continue

        ham_graph = None
        ham_graph_cpu = None
        if shared_ham_graphs is not None:
            ham_graph = shared_ham_graphs.get(mol)
        if ham_graph is None:
            ham_graph = precompute_mol_graph(mol)
        ham_graph_cpu = ham_graph
        if ham_graph is not None:
            cached_graph = device_graph_cache.get(mol)
            if cached_graph is None:
                cached_graph = ham_graph.to(dev)
                device_graph_cache[mol] = cached_graph
            ham_graph = cached_graph

        ep_rewards: List[float] = []
        ep_improvements: List[float] = []
        ep_pre_improvements: List[float] = []
        ep_final_opt_gains: List[float] = []
        ep_pre_errors_mha: List[float] = []
        ep_post_errors_mha: List[float] = []

        ref_energy = get_reference_energy(mol)

        for _ in range(n_eps):
            reset_out = env.reset()
            state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
            edge_map = build_agent_to_env_edge_map(ham_graph_cpu, env)
            hidden = None
            done = False
            total_reward = 0.0
            used_edges = set()

            prev_reward = 0.0

            for _step in range(max_steps):
                if done:
                    break
                # Use the same rich 8D online state representation as PPO/BC,
                # not the raw 2D environment state.  The old raw-state path
                # was padded in Agent.forward(), causing a severe train/eval
                # state-distribution mismatch.
                state_vec = build_online_state_features(
                    env,
                    raw_state=state,
                    step_num=_step,
                    max_steps=max_steps,
                    prev_reward=prev_reward,
                )
                graph_dyn = append_graph_dynamics_from_graph(ham_graph_cpu)
                state_vec = np.concatenate([state_vec, graph_dyn]).astype(np.float32, copy=False)
                state_t = torch.FloatTensor(state_vec).unsqueeze(0).unsqueeze(0).to(dev)
                qstate = {
                    "graph": ham_graph,
                    "gate_idx": torch.zeros(1, 1, dtype=torch.long, device=dev),
                    "qubit_idx": torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
                    "phi": torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
                }
                with torch.no_grad():
                    gate_out, qubit_out, angle_out, _, _, hidden = agent(state_t, hidden, qstate)

                gate_action = gate_out["gate_logits"][0, 0].argmax().item()
                q_logits = qubit_out["qubit_logits"][0, 0].clone()
                for used_edge in used_edges:
                    q_logits[used_edge] = -1e9
                edge_action_agent = int(q_logits.argmax())
                if rerank_topk > 1 and rerank_method == "half_step_grad":
                    k = min(int(rerank_topk), int(q_logits.numel()))
                    cand_edges = [int(x) for x in torch.topk(q_logits, k=k).indices.tolist()]
                    scored = []
                    for ce in cand_edges:
                        env_ce = int(edge_map.get(ce, ce))
                        try:
                            pri = env.half_step((gate_action, env_ce, [angle_out["mu"][0, 0, 0].item()]))
                            pri_l = [float(x) for x in np.asarray(pri).reshape(-1).tolist()]
                            grad0 = pri_l[1] if len(pri_l) > 1 else 0.0
                            scored.append((abs(grad0), ce))
                        except Exception:
                            scored.append((float("-inf"), ce))
                    edge_action_agent = max(scored, key=lambda x: x[0])[1]
                used_edges.add(edge_action_agent)
                edge_action = int(edge_map.get(edge_action_agent, edge_action_agent))
                phi_action = angle_out["mu"][0, 0, 0].item()

                try:
                    state, reward, done, obs = env.step((gate_action, edge_action, [phi_action]))
                    _ = obs
                    reward_f = float(np.asarray(reward).flat[0])
                    total_reward += reward_f
                    try:
                        prev_reward = float(np.asarray(state, dtype=np.float32).reshape(-1)[0])
                    except Exception:
                        prev_reward = reward_f
                except Exception as exc:
                    logger.debug("eval step error (%s): %s", mol, exc)
                    done = True

            ep_rewards.append(total_reward)
            basic_e = getattr(env, "basic_energy", 0.0)
            pre_e = getattr(env, "pre_final_energy", getattr(env, "energy", 0.0))
            final_e = getattr(env, "post_final_energy", getattr(env, "energy", 0.0))
            pre_imp = float(getattr(env, "pre_final_improvement", float(basic_e - pre_e)))
            post_imp = float(basic_e - final_e)
            final_opt_gain = float(getattr(env, "final_opt_gain", post_imp - pre_imp))

            ep_improvements.append(post_imp)
            ep_pre_improvements.append(pre_imp)
            ep_final_opt_gains.append(final_opt_gain)
            ep_pre_errors_mha.append(abs(float(pre_e) - float(ref_energy)) * 1000.0)
            ep_post_errors_mha.append(abs(float(final_e) - float(ref_energy)) * 1000.0)

        results[mol] = {
            "reference_energy": float(ref_energy),
            "mean_reward": float(np.mean(ep_rewards)) if ep_rewards else 0.0,
            "mean_improvement": float(np.mean(ep_improvements)) if ep_improvements else 0.0,
            "mean_pre_final_improvement": float(np.mean(ep_pre_improvements)) if ep_pre_improvements else 0.0,
            "mean_final_opt_gain": float(np.mean(ep_final_opt_gains)) if ep_final_opt_gains else 0.0,
            "mean_pre_error_mha": float(np.mean(ep_pre_errors_mha)) if ep_pre_errors_mha else 0.0,
            "mean_post_error_mha": float(np.mean(ep_post_errors_mha)) if ep_post_errors_mha else 0.0,
            "success_1p6mha_pre": float(np.mean([x <= 1.6 for x in ep_pre_errors_mha])) if ep_pre_errors_mha else 0.0,
            "success_1p6mha_post": float(np.mean([x <= 1.6 for x in ep_post_errors_mha])) if ep_post_errors_mha else 0.0,
            "success_rate": float(np.mean([x > 0.01 for x in ep_improvements])) if ep_improvements else 0.0,
            "episodes": int(n_eps),
        }
    return results


def compute_aggregate(metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    if not metrics:
        return {
            "count": 0,
            "mean_reward": 0.0,
            "mean_improvement": 0.0,
            "mean_pre_final_improvement": 0.0,
            "mean_final_opt_gain": 0.0,
            "mean_pre_error_mha": 0.0,
            "mean_post_error_mha": 0.0,
            "success_1p6mha_pre": 0.0,
            "success_1p6mha_post": 0.0,
            "success_rate": 0.0,
        }
    rewards = [entry["mean_reward"] for entry in metrics.values()]
    improvements = [entry["mean_improvement"] for entry in metrics.values()]
    pre_improvements = [entry.get("mean_pre_final_improvement", entry["mean_improvement"]) for entry in metrics.values()]
    final_opt_gains = [entry.get("mean_final_opt_gain", 0.0) for entry in metrics.values()]
    pre_errors_mha = [entry.get("mean_pre_error_mha", 0.0) for entry in metrics.values()]
    post_errors_mha = [entry.get("mean_post_error_mha", 0.0) for entry in metrics.values()]
    success_1p6_pre = [entry.get("success_1p6mha_pre", 0.0) for entry in metrics.values()]
    success_1p6_post = [entry.get("success_1p6mha_post", 0.0) for entry in metrics.values()]
    success = [entry["success_rate"] for entry in metrics.values()]
    return {
        "count": len(metrics),
        "mean_reward": float(np.mean(rewards)),
        "mean_improvement": float(np.mean(improvements)),
        "mean_pre_final_improvement": float(np.mean(pre_improvements)),
        "mean_final_opt_gain": float(np.mean(final_opt_gains)),
        "mean_pre_error_mha": float(np.mean(pre_errors_mha)),
        "mean_post_error_mha": float(np.mean(post_errors_mha)),
        "success_1p6mha_pre": float(np.mean(success_1p6_pre)),
        "success_1p6mha_post": float(np.mean(success_1p6_post)),
        "success_rate": float(np.mean(success)),
    }


def run_bc_stage(
    mode_name: str,
    hetero_mode: bool,
    train_molecules: List[str],
    args,
    protocol_dir: Path,
    shared_ham_graphs: Optional[Dict[str, object]] = None,
    curriculum_molecules: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    curriculum_molecules: explicit list of molecules for this phase.
                         If None, all train_molecules are used (no curriculum).
    """
    agent = make_agent(hetero_mode).to(args.device)
    from training import BCTrainer

    # Use curriculum subset if provided, otherwise fall back to full train set
    mols_for_phase = curriculum_molecules if curriculum_molecules is not None else train_molecules

    trainer = BCTrainer(
        agent,
        traj_dir=args.traj_dir,
        molecules=mols_for_phase,
        device=args.device,
        lr=float(args.bc_lr),
        max_samples_per_mol=args.max_samples_per_mol,
        max_steps=args.max_steps,
        mol_graphs=shared_ham_graphs,
        val_split=0.1,
        early_stopping_patience=8,
        sampling_mode=getattr(args, "bc_sampling_mode", "balanced"),
    )
    ckpt_path = protocol_dir / f"{mode_name}_bc.pt"
    history = trainer.train(
        num_epochs=args.bc_epochs,
        log_interval=args.bc_log_interval,
        save_path=str(ckpt_path),
        batch_size=args.bc_batch_size,
        num_workers=args.bc_num_workers,
        pin_memory=args.bc_pin_memory,
    )
    history_path = protocol_dir / f"{mode_name}_bc_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    best_ckpt = None
    if trainer._best_state_dict:
        best_ckpt = protocol_dir / f"{mode_name}_best_bc.pt"
        torch.save(trainer._best_state_dict, best_ckpt)
    final_loss = history["total_loss"][-1] if history.get("total_loss") else None
    best_loss = min(history["total_loss"]) if history.get("total_loss") else None
    val_loss = history.get("val_loss", [None])[-1]
    return {
        "checkpoint": str(best_ckpt if best_ckpt is not None else ckpt_path),
        "final_checkpoint": str(ckpt_path),
        "history_path": str(history_path),
        "final_loss": final_loss,
        "best_loss": best_loss,
        "val_loss": val_loss,
        "epochs": args.bc_epochs,
        "curriculum_molecules": mols_for_phase,
        "best_bc": str(best_ckpt) if best_ckpt is not None else None,
    }


def run_curriculum_bc_stage(
    mode_name: str,
    hetero_mode: bool,
    train_molecules: List[str],
    args,
    protocol_dir: Path,
    shared_ham_graphs: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Multi-phase curriculum BC: train on easy molecules first, then gradually expand.
    Phase boundaries are defined as fractions of bc_epochs via --curriculum_epochs.
    Molecules are sorted by electron count (ascending = easy → hard).
    """
    from mol_db import MOLECULE_INFO

    # Parse phase fractions
    phase_fracs = [float(x) for x in args.curriculum_epochs.split(",")]
    easy_frac = args.curriculum_easy_fraction

    # Sort molecules by electron count (ascending)
    def _n_e(mol: str) -> int:
        return MOLECULE_INFO.get(mol, (99, 0))[0]

    sorted_mols = sorted(train_molecules, key=_n_e)
    n_total = len(sorted_mols)

    # Build per-phase molecule subsets
    phases = []
    for i, frac in enumerate(phase_fracs):
        cutoff = int(easy_frac * n_total * (i + 1) / max(i, 0.001) + 0.5)
        cutoff = min(cutoff, n_total)
        start = int(easy_frac * n_total * i / max(i, 0.001) + 0.5) if i > 0 else 0
        start = min(start, n_total)
        phases.append(sorted_mols[start:cutoff])

    total_epochs = args.bc_epochs
    all_histories = []
    best_val_loss = float("inf")
    best_checkpoint = None

    # Curriculum must train a single agent progressively.  The previous
    # implementation re-created the agent inside each phase, so later phases did
    # not inherit what earlier phases learned; it also failed to materialize the
    # canonical <mode>_bc.pt checkpoint when the final curriculum fraction was
    # exactly 1.0.  Keep one agent and always publish a final checkpoint.
    agent = make_agent(hetero_mode).to(args.device)
    from training import BCTrainer
    last_phase_ckpt = None

    for phase_idx, mol_subset in enumerate(phases):
        n_e = _n_e(mol_subset[-1]) if mol_subset else 99
        phase_epochs = int(total_epochs * (phase_fracs[phase_idx] - (phase_fracs[phase_idx - 1] if phase_idx > 0 else 0))) if phase_idx > 0 else int(total_epochs * phase_fracs[phase_idx])
        phase_epochs = max(phase_epochs, 2)
        logger.info(
            f"[CURRICULUM] phase {phase_idx + 1}/{len(phases)}: "
            f"n_e≤{n_e}, mols={len(mol_subset)}, epochs={phase_epochs}, "
            f"molecules={mol_subset[:5]}{'...' if len(mol_subset) > 5 else ''}"
        )

        trainer = BCTrainer(
            agent,
            traj_dir=args.traj_dir,
            molecules=mol_subset,
            device=args.device,
            lr=float(args.bc_lr),
            max_samples_per_mol=args.max_samples_per_mol,
            max_steps=args.max_steps,
            mol_graphs=shared_ham_graphs,
            val_split=0.1,
            early_stopping_patience=6,
            sampling_mode=getattr(args, "bc_sampling_mode", "balanced"),
        )

        phase_ckpt = protocol_dir / f"{mode_name}_curriculum_phase{phase_idx}.pt"
        last_phase_ckpt = phase_ckpt
        history = trainer.train(
            num_epochs=phase_epochs,
            log_interval=args.bc_log_interval,
            save_path=str(phase_ckpt),
            batch_size=args.bc_batch_size,
            num_workers=args.bc_num_workers,
            pin_memory=args.bc_pin_memory,
        )

        if trainer._best_state_dict is not None and trainer._best_val_loss < best_val_loss:
            best_val_loss = trainer._best_val_loss
            best_checkpoint = str(protocol_dir / f"{mode_name}_best_bc.pt")
            torch.save(trainer._best_state_dict, best_checkpoint)

        all_histories.append({"phase": phase_idx, "history": history, "molecules": mol_subset})

    # Final full training phase (remaining epochs after curriculum phases)
    remaining_epochs = total_epochs - int(total_epochs * phase_fracs[-1]) if phase_fracs else 0
    final_ckpt = protocol_dir / f"{mode_name}_bc.pt"
    if remaining_epochs > 0:
        logger.info(f"[CURRICULUM] final phase: all {len(train_molecules)} molecules, epochs={remaining_epochs}")
        trainer = BCTrainer(
            agent,
            traj_dir=args.traj_dir,
            molecules=train_molecules,
            device=args.device,
            lr=float(args.bc_lr),
            max_samples_per_mol=args.max_samples_per_mol,
            max_steps=args.max_steps,
            mol_graphs=shared_ham_graphs,
            val_split=0.1,
            early_stopping_patience=8,
            sampling_mode=getattr(args, "bc_sampling_mode", "balanced"),
        )
        history = trainer.train(
            num_epochs=remaining_epochs,
            log_interval=args.bc_log_interval,
            save_path=str(final_ckpt),
            batch_size=args.bc_batch_size,
            num_workers=args.bc_num_workers,
            pin_memory=args.bc_pin_memory,
        )
        if trainer._best_state_dict is not None and trainer._best_val_loss < best_val_loss:
            best_val_loss = trainer._best_val_loss
            best_checkpoint = str(protocol_dir / f"{mode_name}_best_bc.pt")
            torch.save(trainer._best_state_dict, best_checkpoint)
        all_histories.append({"phase": "final", "history": history, "molecules": train_molecules})
    else:
        # Use the continuously trained agent from the last curriculum phase as
        # the canonical checkpoint expected by downstream evaluation/PPO code.
        final_ckpt.parent.mkdir(parents=True, exist_ok=True)
        if last_phase_ckpt is not None and last_phase_ckpt.exists():
            import shutil
            shutil.copy2(last_phase_ckpt, final_ckpt)
        else:
            torch.save(agent.state_dict(), final_ckpt)
        logger.info(f"[CURRICULUM] final checkpoint materialized → {final_ckpt}")

    # Flatten histories
    flat_history: Dict[str, List] = {"total_loss": [], "qubit_loss": [], "angle_loss": [], "entropy": [], "val_loss": []}
    for ph in all_histories:
        for k in flat_history:
            flat_history[k].extend(ph["history"].get(k, []))
    # Remove None from val_loss
    flat_history["val_loss"] = [v for v in flat_history["val_loss"] if v is not None]

    history_path = protocol_dir / f"{mode_name}_bc_history.json"
    with open(history_path, "w") as f:
        json.dump(flat_history, f, indent=2)

    eval_ckpt = best_checkpoint if best_checkpoint is not None else str(final_ckpt)
    return {
        "checkpoint": eval_ckpt,
        "final_checkpoint": str(final_ckpt),
        "best_bc": best_checkpoint,
        "history_path": str(history_path),
        "final_loss": flat_history["total_loss"][-1] if flat_history["total_loss"] else None,
        "best_loss": min(flat_history["total_loss"]) if flat_history["total_loss"] else None,
        "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
        "epochs": total_epochs,
        "phases": [{"phase": p["phase"], "n_mols": len(p["molecules"])} for p in all_histories],
        "all_molecules": train_molecules,
    }


def run_ppo_stage(
    mode_name: str,
    hetero_mode: bool,
    bc_checkpoint: str | Path,
    train_molecules: List[str],
    eval_molecules: List[str],
    args,
    protocol_dir: Path,
    shared_ham_graphs: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    agent = load_agent(bc_checkpoint, hetero_mode, args.device)
    from models import Critic
    from training import PPOTrainer

    critic = Critic(TOTAL_STATE_DIM, HIDDEN_DIM).to(args.device)
    ppo_ckpt = protocol_dir / f"{mode_name}_ppo.pt"
    ppo = PPOTrainer(
        agent,
        build_env,
        molecules=train_molecules,
        device=args.device,
        lr=float(args.ppo_lr),
        critic=critic,
        max_cycles=args.ppo_cycles,
        max_steps=args.max_steps,
        eval_interval=args.ppo_eval_interval,
        save_path=str(ppo_ckpt),
        ham_graphs=shared_ham_graphs,
        freeze_backbone=getattr(args, "ppo_freeze_backbone", True),
        eval_molecules=eval_molecules or train_molecules,
        eval_episodes=max(1, min(getattr(args, "eval_eps", 1), 1)),
        normalize_rewards=getattr(args, "ppo_normalize_rewards", False),
        use_halfstep_guidance=getattr(args, "ppo_use_halfstep_guidance", False),
        halfstep_topk=getattr(args, "ppo_halfstep_topk", 0),
        halfstep_guidance_weight=getattr(args, "ppo_halfstep_guidance_weight", 0.1),
        train_mode=getattr(args, "ppo_train_mode", "angle_only"),
        discrete_action_strategy=getattr(args, "ppo_discrete_action_strategy", "argmax"),
        angle_exploration_scale=getattr(args, "ppo_angle_exploration_scale", 0.25),
        ppo_reward_mode=getattr(args, "ppo_reward_mode", "env"),
    )
    history = ppo.train()
    history_path = protocol_dir / f"{mode_name}_ppo_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2, default=str)
    final_path = ppo_ckpt.with_name(f"{ppo_ckpt.stem}_final{ppo_ckpt.suffix}")
    actual_final = final_path if final_path.exists() else ppo_ckpt
    final_mean_reward = None
    if history.get("mol_rewards"):
        last_rewards = [vals[-1] for vals in history["mol_rewards"].values() if vals]
        if last_rewards:
            final_mean_reward = float(np.mean(last_rewards))
    return {
        "checkpoint": str(ppo_ckpt),
        "eval_checkpoint": str(ppo_ckpt),
        "final_checkpoint": str(actual_final),
        "history_path": str(history_path),
        "cycles": args.ppo_cycles,
        "final_mean_reward": final_mean_reward,
    }


def summarize_stage_eval(
    agent_path: str | Path,
    hetero_mode: bool,
    molecules: List[str],
    args,
    shared_ham_graphs: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    agent = load_agent(agent_path, hetero_mode, args.device)
    metrics = evaluate_agent(
        agent,
        molecules,
        args.device,
        args.eval_eps,
        args.max_steps,
        shared_ham_graphs=shared_ham_graphs,
        rerank_topk=getattr(args, "bc_eval_rerank_topk", 1),
        rerank_method=getattr(args, "bc_eval_rerank_method", "none"),
    )
    return {
        "per_molecule": metrics,
        "aggregate": compute_aggregate(metrics),
    }


def choose_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def parse_seed_values(seed_text: str) -> List[int]:
    return [int(item.strip()) for item in seed_text.split(",") if item.strip()]


def prepare_protocol_resources(protocol, traj_dir: str | Path, max_steps: int, final_opt_steps_train=None, final_opt_steps_eval=None, final_opt_method_train=None, final_opt_method_eval=None) -> Tuple[Dict[str, object], Dict[str, object]]:
    global _BUILD_ENV_MAX_STEPS, _BUILD_ENV_FINAL_OPT_STEPS_TRAIN, _BUILD_ENV_FINAL_OPT_STEPS_EVAL, _BUILD_ENV_FINAL_OPT_METHOD_TRAIN, _BUILD_ENV_FINAL_OPT_METHOD_EVAL
    _BUILD_ENV_MAX_STEPS = max_steps
    _BUILD_ENV_FINAL_OPT_STEPS_TRAIN = final_opt_steps_train
    _BUILD_ENV_FINAL_OPT_STEPS_EVAL = final_opt_steps_eval
    _BUILD_ENV_FINAL_OPT_METHOD_TRAIN = final_opt_method_train
    _BUILD_ENV_FINAL_OPT_METHOD_EVAL = final_opt_method_eval

    train_molecules = [canonicalize_molecule_name(name) for name in protocol.train]
    id_eval = [canonicalize_molecule_name(name) for name in protocol.id_eval]
    ood_eval = [canonicalize_molecule_name(name) for name in protocol.ood_eval]
    all_eval = list(dict.fromkeys(id_eval + ood_eval))
    shared_ham_graphs = prepare_shared_ham_graphs(train_molecules + all_eval)
    resources = {
        "train": train_molecules,
        "id_eval": id_eval,
        "ood_eval": ood_eval,
        "all_eval": all_eval,
        "shared_ham_graphs": shared_ham_graphs,
    }
    return resources, protocol_summary([protocol.name], traj_dir)[protocol.name]


def run_protocol(protocol, seed: int, args, run_dir: Path, resources: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    logger.info("Running protocol=%s seed=%d", protocol.name, seed)
    set_seed(seed)

    protocol_dir = run_dir / protocol.name / f"seed_{seed}"
    protocol_dir.mkdir(parents=True, exist_ok=True)

    if resources is None:
        resources, _ = prepare_protocol_resources(
            protocol,
            args.traj_dir,
            args.max_steps,
            final_opt_steps_train=args.final_opt_steps_train,
            final_opt_steps_eval=args.final_opt_steps_eval,
            final_opt_method_train=args.final_opt_method_train,
            final_opt_method_eval=args.final_opt_method_eval,
        )

    train_molecules = list(resources["train"])
    id_eval = list(resources["id_eval"])
    ood_eval = list(resources["ood_eval"])
    all_eval = list(resources["all_eval"])
    shared_ham_graphs = resources["shared_ham_graphs"]

    per_mode: Dict[str, Dict[str, object]] = {}
    for mode_name, hetero_mode in (("hetero", True), ("homo", False)):
        # Choose BC stage: curriculum or standard
        if getattr(args, "curriculum", False):
            bc_stage = run_curriculum_bc_stage(
                mode_name,
                hetero_mode,
                train_molecules,
                args,
                protocol_dir,
                shared_ham_graphs=shared_ham_graphs,
            )
        else:
            bc_stage = run_bc_stage(
                mode_name,
                hetero_mode,
                train_molecules,
                args,
                protocol_dir,
                shared_ham_graphs=shared_ham_graphs,
            )
        bc_eval = {
            "id": summarize_stage_eval(
                bc_stage["checkpoint"],
                hetero_mode,
                id_eval,
                args,
                shared_ham_graphs=shared_ham_graphs,
            ),
            "ood": summarize_stage_eval(
                bc_stage["checkpoint"],
                hetero_mode,
                ood_eval,
                args,
                shared_ham_graphs=shared_ham_graphs,
            ),
            "all": summarize_stage_eval(
                bc_stage["checkpoint"],
                hetero_mode,
                all_eval,
                args,
                shared_ham_graphs=shared_ham_graphs,
            ),
        }

        ppo_stage = None
        ppo_eval = None
        if not args.skip_ppo:
            ppo_stage = run_ppo_stage(
                mode_name,
                hetero_mode,
                bc_stage["checkpoint"],
                train_molecules,
                id_eval,
                args,
                protocol_dir,
                shared_ham_graphs=shared_ham_graphs,
            )
            ppo_eval = {
                "id": summarize_stage_eval(
                    ppo_stage["eval_checkpoint"],
                    hetero_mode,
                    id_eval,
                    args,
                    shared_ham_graphs=shared_ham_graphs,
                ),
                "ood": summarize_stage_eval(
                    ppo_stage["eval_checkpoint"],
                    hetero_mode,
                    ood_eval,
                    args,
                    shared_ham_graphs=shared_ham_graphs,
                ),
                "all": summarize_stage_eval(
                    ppo_stage["eval_checkpoint"],
                    hetero_mode,
                    all_eval,
                    args,
                    shared_ham_graphs=shared_ham_graphs,
                ),
            }

        per_mode[mode_name] = {
            "hetero_mode": hetero_mode,
            "bc": bc_stage,
            "bc_eval": bc_eval,
            "ppo": ppo_stage,
            "ppo_eval": ppo_eval,
        }

    result = {
        "protocol": protocol.name,
        "description": protocol.description,
        "seed": seed,
        "train": train_molecules,
        "id_eval": id_eval,
        "ood_eval": ood_eval,
        "results": per_mode,
    }
    result_path = protocol_dir / "results.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    result["result_path"] = str(result_path)
    return result


def mean_std(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "std": None, "n": 0}
    if len(values) == 1:
        return {"mean": float(values[0]), "std": 0.0, "n": 1}
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)), "n": len(values)}


def aggregate_across_seeds(runs: List[Dict[str, object]]) -> Dict[str, object]:
    summary: Dict[str, object] = {}
    stage_specs = [
        ("bc_eval", "all", "bc_all"),
        ("bc_eval", "id", "bc_id"),
        ("bc_eval", "ood", "bc_ood"),
        ("ppo_eval", "all", "ppo_all"),
        ("ppo_eval", "id", "ppo_id"),
        ("ppo_eval", "ood", "ppo_ood"),
    ]

    for mode_name in ("hetero", "homo"):
        mode_summary: Dict[str, object] = {}
        for stage_key, split_key, alias in stage_specs:
            rewards: List[float] = []
            improvements: List[float] = []
            pre_improvements: List[float] = []
            final_opt_gains: List[float] = []
            pre_errors_mha: List[float] = []
            post_errors_mha: List[float] = []
            success_1p6_pre: List[float] = []
            success_1p6_post: List[float] = []
            success_rates: List[float] = []
            for run in runs:
                mode_data = run["results"][mode_name]
                stage_data = mode_data.get(stage_key)
                if not stage_data:
                    continue
                aggregate = stage_data[split_key]["aggregate"]
                rewards.append(aggregate["mean_reward"])
                improvements.append(aggregate["mean_improvement"])
                pre_improvements.append(aggregate.get("mean_pre_final_improvement", aggregate["mean_improvement"]))
                final_opt_gains.append(aggregate.get("mean_final_opt_gain", 0.0))
                pre_errors_mha.append(aggregate.get("mean_pre_error_mha", 0.0))
                post_errors_mha.append(aggregate.get("mean_post_error_mha", 0.0))
                success_1p6_pre.append(aggregate.get("success_1p6mha_pre", 0.0))
                success_1p6_post.append(aggregate.get("success_1p6mha_post", 0.0))
                success_rates.append(aggregate["success_rate"])
            mode_summary[alias] = {
                "mean_reward": mean_std(rewards),
                "mean_improvement": mean_std(improvements),
                "mean_pre_final_improvement": mean_std(pre_improvements),
                "mean_final_opt_gain": mean_std(final_opt_gains),
                "mean_pre_error_mha": mean_std(pre_errors_mha),
                "mean_post_error_mha": mean_std(post_errors_mha),
                "success_1p6mha_pre": mean_std(success_1p6_pre),
                "success_1p6mha_post": mean_std(success_1p6_post),
                "success_rate": mean_std(success_rates),
            }

        bc_losses = [run["results"][mode_name]["bc"]["final_loss"] for run in runs if run["results"][mode_name]["bc"]["final_loss"] is not None]
        mode_summary["bc_final_loss"] = mean_std(bc_losses)

        if runs and runs[0]["results"][mode_name].get("ppo") is not None:
            ppo_rewards = [
                run["results"][mode_name]["ppo"]["final_mean_reward"]
                for run in runs
                if run["results"][mode_name]["ppo"] and run["results"][mode_name]["ppo"]["final_mean_reward"] is not None
            ]
            mode_summary["ppo_final_mean_reward"] = mean_std(ppo_rewards)
        summary[mode_name] = mode_summary

    deltas: Dict[str, object] = {}
    for alias in ("bc_all", "bc_id", "bc_ood", "ppo_all", "ppo_id", "ppo_ood"):
        hetero_imp = summary["hetero"].get(alias, {}).get("mean_improvement", {}).get("mean")
        homo_imp = summary["homo"].get(alias, {}).get("mean_improvement", {}).get("mean")
        hetero_reward = summary["hetero"].get(alias, {}).get("mean_reward", {}).get("mean")
        homo_reward = summary["homo"].get(alias, {}).get("mean_reward", {}).get("mean")
        if hetero_imp is None or homo_imp is None:
            continue
        deltas[alias] = {
            "mean_improvement_delta": float(hetero_imp - homo_imp),
            "mean_reward_delta": float(hetero_reward - homo_reward) if hetero_reward is not None and homo_reward is not None else None,
        }
    summary["hetero_minus_homo"] = deltas
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Canonical BC→PPO benchmark for hetero vs homo graph ablations")
    parser.add_argument("--protocols", default="paper_small", help="Comma-separated protocol names or 'all'")
    parser.add_argument("--seeds", default="0", help="Comma-separated random seeds")
    parser.add_argument("--device", default="auto", help="Device string, e.g. auto/cpu/cuda:0")
    parser.add_argument("--traj_dir", default=str(SRC / "data" / "trajectories_adapt"))
    parser.add_argument("--out_dir", default=str(ROOT / "outputs"))
    parser.add_argument("--bc_epochs", type=int, default=5)
    parser.add_argument("--bc_batch_size", type=int, default=32)
    parser.add_argument("--bc_lr", type=float, default=3e-4)
    parser.add_argument("--bc_log_interval", type=int, default=200)
    parser.add_argument("--bc_num_workers", type=int, default=None)
    parser.add_argument("--bc_sampling_mode", type=str, default="balanced", choices=["balanced", "flat"],
                        help="BC sampling: balanced=per-molecule round-robin; flat=sample-level indexing so trajectory oversampling changes gradient frequency")
    parser.add_argument("--bc_pin_memory", type=lambda x: str(x).lower() in {"1", "true", "yes", "y"}, default=None)
    parser.add_argument("--ppo_cycles", type=int, default=5)
    parser.add_argument("--ppo_lr", type=float, default=5e-5)
    parser.add_argument("--ppo_eval_interval", type=int, default=5)
    parser.add_argument("--eval_eps", type=int, default=2)
    parser.add_argument("--bc_eval_rerank_topk", type=int, default=1)
    parser.add_argument("--bc_eval_rerank_method", type=str, default="none", choices=["none", "half_step_grad"])
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--max_samples_per_mol", type=int, default=2000)
    parser.add_argument("--ppo_freeze_backbone", type=lambda x: str(x).lower() in {"1", "true", "yes", "y"}, default=True)
    parser.add_argument("--ppo_normalize_rewards", type=lambda x: str(x).lower() in {"1", "true", "yes", "y"}, default=False)
    parser.add_argument("--ppo_use_halfstep_guidance", type=lambda x: str(x).lower() in {"1", "true", "yes", "y"}, default=False)
    parser.add_argument("--ppo_halfstep_topk", type=int, default=0)
    parser.add_argument("--ppo_halfstep_guidance_weight", type=float, default=0.1)
    parser.add_argument("--ppo_train_mode", type=str, default="angle_only", choices=["angle_only", "heads", "all"])
    parser.add_argument("--ppo_discrete_action_strategy", type=str, default="argmax", choices=["argmax", "sample"])
    parser.add_argument("--ppo_angle_exploration_scale", type=float, default=0.25)
    parser.add_argument("--ppo_reward_mode", type=str, default="env", choices=["env", "final_improvement", "terminal_improvement"])
    parser.add_argument("--final_opt_steps_train", type=int, default=None)
    parser.add_argument("--final_opt_steps_eval", type=int, default=None)
    parser.add_argument("--final_opt_method_train", type=str, default=None, choices=[None, "adam", "BFGS", "L-BFGS-B", "COBYLA", "Nelder-Mead"])
    parser.add_argument("--final_opt_method_eval", type=str, default=None, choices=[None, "adam", "BFGS", "L-BFGS-B", "COBYLA", "Nelder-Mead"])
    parser.add_argument("--skip_ppo", action="store_true")
    parser.add_argument("--dry_protocol_check", action="store_true")
    parser.add_argument("--curriculum", action="store_true", help="Enable curriculum learning (easy→hard molecules)")
    parser.add_argument("--curriculum_epochs", type=str, default="0.3,0.6,1.0",
                        help="Comma-separated epoch fractions that define curriculum phase boundaries. "
                             "E.g. '0.3,0.6,1.0' means: Phase 1 covers 30%% of bc_epochs, Phase 2 covers 30%%-60%%, Phase 3 covers 60%%-100%%. "
                             "Molecules are sorted by electron count (easy→hard).")
    parser.add_argument("--curriculum_easy_fraction", type=float, default=0.3,
                        help="Fraction of easiest molecules per curriculum phase. "
                             "E.g. 0.3 with 30 molecules = first 9 easy molecules in Phase 1.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.device = choose_device(args.device)
    seed_values = parse_seed_values(args.seeds)
    protocol_names = [item.strip() for item in args.protocols.split(",") if item.strip()]

    protocol_info = protocol_summary(protocol_names, args.traj_dir)
    if args.dry_protocol_check:
        print(json.dumps({"device": args.device, "protocols": protocol_info}, indent=2))
        return

    prepared_resources: Dict[str, Dict[str, object]] = {}
    for protocol in get_protocols(protocol_names):
        resources, validation = prepare_protocol_resources(
            protocol,
            args.traj_dir,
            args.max_steps,
            final_opt_steps_train=args.final_opt_steps_train,
            final_opt_steps_eval=args.final_opt_steps_eval,
            final_opt_method_train=args.final_opt_method_train,
            final_opt_method_eval=args.final_opt_method_eval,
        )
        missing = validation["missing_train_trajectories"]
        if missing:
            raise RuntimeError(f"Protocol {protocol.name} is missing train trajectories for: {missing}")
        prepared_resources[protocol.name] = resources
        protocol_info[protocol.name] = {
            **protocol_info[protocol.name],
            "precomputed_graphs": sorted(resources["shared_ham_graphs"].keys()),
        }

    run_dir = Path(args.out_dir) / f"benchmark_{dt.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "protocols.json", "w") as f:
        json.dump(protocol_info, f, indent=2)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    all_results: Dict[str, List[Dict[str, object]]] = {}
    for protocol in get_protocols(protocol_names):
        protocol_runs: List[Dict[str, object]] = []
        resources = prepared_resources[protocol.name]
        for seed in seed_values:
            protocol_runs.append(run_protocol(protocol, seed, args, run_dir, resources=resources))
        all_results[protocol.name] = protocol_runs

    aggregate = {name: aggregate_across_seeds(runs) for name, runs in all_results.items()}
    payload = {
        "config": vars(args),
        "protocols": protocol_info,
        "runs": all_results,
        "aggregate": aggregate,
    }
    with open(run_dir / "benchmark_results.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)

    print(json.dumps({"output_dir": str(run_dir), "aggregate": aggregate}, indent=2))


if __name__ == "__main__":
    main()
