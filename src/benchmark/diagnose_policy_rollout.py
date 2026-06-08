#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for p in (SRC, SRC / "model", SRC / "benchmark"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import benchmark.run_bc_ppo_benchmark as bench
from benchmark.run_bc_ppo_benchmark import build_agent_to_env_edge_map, build_env, load_agent
from training.bc_trainer import precompute_mol_graph
from training.state_features import append_graph_dynamics, append_graph_dynamics_from_graph, build_online_state_features


def _safe_float(x, default=None):
    if x is None:
        return default
    try:
        return float(x)
    except Exception:
        return default


def rollout(
    agent,
    mol: str,
    hetero: bool,
    max_steps: int,
    device: str,
    reset_hidden_each_step: bool = False,
    rerank_topk: int = 1,
    rerank_method: str = "none",
):
    env = build_env(mol)
    env.is_eval = True
    reset_out = env.reset()
    state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
    hidden = None
    used_edges = set()
    rows = []
    dev = torch.device(device)
    ham_graph_cpu = precompute_mol_graph(mol)
    edge_map = build_agent_to_env_edge_map(ham_graph_cpu, env)
    ham_graph = ham_graph_cpu.to(dev) if ham_graph_cpu is not None else None
    prev_reward = 0.0
    for step in range(max_steps):
        state_vec = build_online_state_features(
            env,
            raw_state=state,
            step_num=step,
            max_steps=max_steps,
            prev_reward=prev_reward,
        )
        graph_dyn = append_graph_dynamics_from_graph(ham_graph_cpu)
        state_vec = np.concatenate([state_vec, graph_dyn]).astype(np.float32, copy=False)
        state_t = torch.tensor(state_vec, dtype=torch.float32, device=dev).view(1, 1, -1)
        qstate = {
            "graph": ham_graph,
            "gate_idx": torch.zeros(1, 1, dtype=torch.long, device=dev),
            "qubit_idx": torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
            "phi": torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
        }
        with torch.no_grad():
            h_in = None if reset_hidden_each_step else hidden
            gate_out, qubit_out, angle_out, _, _, hidden = agent(state_t, h_in, qstate)
            if reset_hidden_each_step:
                hidden = None
        gate_logits = gate_out["gate_logits"][0, 0].detach().cpu()
        q_logits = qubit_out["qubit_logits"][0, 0].detach().cpu()
        gate = int(gate_logits.argmax())
        masked = q_logits.clone()
        for e in used_edges:
            if 0 <= e < masked.numel():
                masked[e] = -1e9
        edge = int(masked.argmax())
        phi = float(angle_out["mu"][0, 0, 0].detach().cpu())
        rerank_debug = None
        if rerank_topk > 1 and rerank_method == "half_step_grad":
            k = min(int(rerank_topk), int(masked.numel()))
            cand_edges = [int(x) for x in torch.topk(masked, k=k).indices.tolist()]
            scored = []
            for ce in cand_edges:
                try:
                    env_ce = int(edge_map.get(ce, ce))
                    pri = env.half_step((gate, env_ce, [phi]))
                    pri_l = [float(x) for x in np.asarray(pri).reshape(-1).tolist()]
                    grad0 = pri_l[1] if len(pri_l) > 1 else 0.0
                    score = abs(grad0)
                    scored.append({"edge": ce, "score": score, "grad0": grad0})
                except Exception as exc:
                    scored.append({"edge": ce, "score": float("-inf"), "error": str(exc)})
            if scored:
                scored.sort(key=lambda r: r.get("score", float("-inf")), reverse=True)
                edge = int(scored[0]["edge"])
                rerank_debug = scored
        edge_action_agent = edge
        edge_action_env = int(edge_map.get(edge_action_agent, edge_action_agent))
        used_edges.add(edge_action_agent)
        try:
            state, reward, done, obs = env.step((gate, edge_action_env, [phi]))
            reward_f = float(np.asarray(reward).flat[0])
            try:
                prev_reward = float(np.asarray(state, dtype=np.float32).reshape(-1)[0])
            except Exception:
                prev_reward = reward_f
        except Exception as exc:
            rows.append({
                "step": step,
                "gate_action": gate,
                "edge_action": edge_action_env,
            "edge_action_agent": edge_action_agent,
            "edge_action_env": edge_action_env,
                "phi": phi,
                "error": str(exc),
            })
            break
        rows.append({
            "step": step,
            "gate_action": gate,
            "edge_action": edge_action_env,
            "edge_action_agent": edge_action_agent,
            "edge_action_env": edge_action_env,
            "phi": phi,
            "reward": reward_f,
            "done": bool(done),
            "energy": _safe_float(getattr(env, "energy", None)),
            "pre_final_energy": _safe_float(getattr(env, "pre_final_energy", None)),
            "post_final_energy": _safe_float(getattr(env, "post_final_energy", None)),
            "rerank": rerank_debug,
        })
        if done:
            break
    return rows


def load_expert(path: Path, mol: str):
    data = json.loads((path / f"{mol}_adapt.json").read_text())
    # use first trajectory/rank-0 as emitted by strong curation; stop when step resets.
    rows = []
    prev_step = -1
    for rec in data:
        step = int(rec.get("step", len(rows)))
        if rows and step <= prev_step:
            break
        rows.append({
            "step": step,
            "type": rec.get("type"),
            "wires": rec.get("wires"),
            "phi": rec.get("phi"),
            "energy": rec.get("energy"),
        })
        prev_step = step
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--hetero", action="store_true")
    ap.add_argument("--mol", default="C2H2")
    ap.add_argument("--traj_dir", default="src/data/trajectories_strong/round4b_c2h2_oversample5")
    ap.add_argument("--max_steps", type=int, default=24)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--reset_hidden_each_step", action="store_true")
    ap.add_argument("--rerank_topk", type=int, default=1)
    ap.add_argument("--rerank_method", default="none", choices=["none", "half_step_grad"])
    args = ap.parse_args()
    agent = load_agent(args.checkpoint, args.hetero, args.device)
    bench._BUILD_ENV_MAX_STEPS = int(args.max_steps)
    agent.eval()
    pred = rollout(
        agent,
        args.mol,
        args.hetero,
        args.max_steps,
        args.device,
        reset_hidden_each_step=args.reset_hidden_each_step,
        rerank_topk=args.rerank_topk,
        rerank_method=args.rerank_method,
    )
    expert = load_expert(ROOT / args.traj_dir, args.mol)
    print(json.dumps({"checkpoint": args.checkpoint, "hetero": args.hetero, "mol": args.mol, "pred": pred, "expert": expert[:len(pred)]}, indent=2))


if __name__ == "__main__":
    main()
