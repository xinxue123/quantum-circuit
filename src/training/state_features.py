from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch

STATE_DIM = 8
GRAPH_DYN_DIM = 16  # maximum extra dimensions for graph dynamics
TOTAL_STATE_DIM = STATE_DIM + GRAPH_DYN_DIM  # = 24


def _as_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _gate_flag(gate_type: Optional[str]) -> float:
    return 1.0 if gate_type == "DoubleExcitation" else 0.0


def _n_wires_norm(wires: Any) -> float:
    try:
        n = len(wires or [])
    except Exception:
        n = 0
    return float(min(max(n / 4.0, 0.0), 1.0))


def build_step_state_features(
    *,
    delta_e: float,
    step_num: int,
    max_steps: int,
    phi: float = 0.0,
    gate_type: Optional[str] = None,
    wires: Any = None,
    energy: Optional[float] = None,
    basic_energy: Optional[float] = None,
    prev_reward: float = 0.0,
) -> np.ndarray:
    max_steps = max(int(max_steps), 1)
    step_frac = float(step_num) / float(max_steps)
    step_frac = min(max(step_frac, 0.0), 1.0)
    remaining_frac = 1.0 - step_frac
    abs_phi = abs(_as_float(phi, 0.0))
    gate_flag = _gate_flag(gate_type)
    wires_norm = _n_wires_norm(wires)
    if energy is not None and basic_energy is not None:
        energy_drop = _as_float(basic_energy) - _as_float(energy)
    else:
        energy_drop = _as_float(delta_e, 0.0)
    vec = np.array(
        [
            _as_float(delta_e, 0.0),
            step_frac,
            remaining_frac,
            abs_phi,
            gate_flag,
            wires_norm,
            energy_drop,
            _as_float(prev_reward, 0.0),
        ],
        dtype=np.float32,
    )
    return vec


def build_bc_state_features(
    step: Dict[str, Any],
    *,
    max_steps: int,
    prev_reward: float = 0.0,
    basic_energy: Optional[float] = None,
) -> np.ndarray:
    return build_step_state_features(
        delta_e=_as_float(step.get("delta_E", 0.0)),
        step_num=int(step.get("step", 0)),
        max_steps=max_steps,
        phi=_as_float(step.get("phi", 0.0)),
        gate_type=step.get("type", "DoubleExcitation"),
        wires=step.get("wires", []),
        energy=_as_float(step.get("energy", 0.0)),
        basic_energy=basic_energy,
        prev_reward=prev_reward,
    )


def build_online_state_features(
    env,
    *,
    raw_state: Any = None,
    step_num: Optional[int] = None,
    max_steps: Optional[int] = None,
    prev_reward: float = 0.0,
) -> np.ndarray:
    """
    Build the 8D state vector for online (PPO) rollout.

    This replaces the bare 2D env.state so the agent always receives
    the same rich 8D signal it was trained on with BC.
    """
    step_idx = int(step_num if step_num is not None else getattr(env, "step_count", 0))
    max_s = int(max_steps if max_steps is not None else getattr(env, "max_steps", 1))
    delta_e = 0.0
    if raw_state is not None:
        try:
            arr = np.asarray(raw_state, dtype=np.float32).reshape(-1)
            if arr.size >= 1:
                delta_e = float(arr[0])
        except Exception:
            pass
    if abs(delta_e) < 1e-12:
        energy_list = getattr(env, "energy_list", None) or []
        if len(energy_list) >= 2:
            try:
                delta_e = float(energy_list[-2]) - float(energy_list[-1])
            except Exception:
                delta_e = 0.0
    ansatz_gates = getattr(env, "ansatz_gates", None) or []
    last_gate = ansatz_gates[-1] if ansatz_gates else None
    prev_gate = last_gate.get("type") if isinstance(last_gate, dict) else getattr(env, "prev_gate_type", None)
    wires = getattr(env, "wires", None)
    if isinstance(last_gate, dict):
        last_wires = last_gate.get("wires", [])
    else:
        last_wires = wires[-1] if isinstance(wires, list) and wires else []
    phi = 0.0
    try:
        if isinstance(last_gate, dict):
            phi = float(last_gate.get("phi", 0.0))
        else:
            final_thetas = getattr(env, "final_thetas", None)
            if final_thetas is not None and len(final_thetas) > 0:
                phi = float(final_thetas[-1])
    except Exception:
        phi = 0.0
    energy_arg = getattr(env, "energy", None) if step_idx > 0 else None
    return build_step_state_features(
        delta_e=delta_e,
        step_num=step_idx,
        max_steps=max_s,
        phi=phi,
        gate_type=prev_gate,
        wires=last_wires,
        energy=energy_arg,
        basic_energy=getattr(env, "basic_energy", None),
        prev_reward=prev_reward,
    )


def _fit_dim(vec: np.ndarray, dim: int) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size >= dim:
        return arr[:dim].astype(np.float32, copy=False)
    return np.pad(arr, (0, dim - arr.size), mode="constant").astype(np.float32, copy=False)


def append_graph_dynamics_from_graph(graph) -> np.ndarray:
    """Return a fixed 16D dynamic graph summary.

    Layout: orb mean/std/max/min (4 each) over dynamic columns +
    occ_pair→virt_pair edge mean/std (4 each) over dynamic edge attrs.
    Missing components are zero-padded.  This makes BC/eval/PPO all consume a
    consistent 24D state instead of silently truncating or padding differently.
    """
    try:
        if graph is None:
            return np.zeros(GRAPH_DYN_DIM, dtype=np.float32)
        parts = []
        orb_x = graph["orb"].x
        if orb_x is not None and orb_x.numel() > 0:
            static_dim = 11 if orb_x.shape[-1] >= 11 else 10
            orb_dyn = orb_x[:, static_dim:] if orb_x.shape[-1] > static_dim else orb_x.new_zeros((orb_x.shape[0], 0))
            if orb_dyn.numel() > 0:
                parts.extend([
                    _fit_dim(orb_dyn.mean(dim=0).detach().cpu().numpy(), 4),
                    _fit_dim(orb_dyn.std(dim=0, unbiased=False).detach().cpu().numpy(), 4),
                    _fit_dim(orb_dyn.max(dim=0).values.detach().cpu().numpy(), 4),
                    _fit_dim(orb_dyn.min(dim=0).values.detach().cpu().numpy(), 4),
                ])
        key = ("occ_pair", "to", "virt_pair")
        if key in graph.edge_attr_dict and graph[key].edge_attr is not None:
            ea = graph[key].edge_attr
            if ea.numel() > 0:
                # Prefer the dynamic tail when present; fall back to all attrs.
                ea_dyn = ea[:, 1:] if ea.shape[-1] > 1 else ea
                parts.extend([
                    _fit_dim(ea_dyn.mean(dim=0).detach().cpu().numpy(), 4),
                    _fit_dim(ea_dyn.std(dim=0, unbiased=False).detach().cpu().numpy(), 4),
                ])
        if not parts:
            return np.zeros(GRAPH_DYN_DIM, dtype=np.float32)
        return _fit_dim(np.concatenate(parts), GRAPH_DYN_DIM)
    except Exception:
        return np.zeros(GRAPH_DYN_DIM, dtype=np.float32)


def append_graph_dynamics(env) -> np.ndarray:
    """Extract a fixed 16D dynamic graph summary from env.obs['graph']."""
    try:
        graph = getattr(env, "obs", {}).get("graph")
        return append_graph_dynamics_from_graph(graph)
    except Exception:
        return np.zeros(GRAPH_DYN_DIM, dtype=np.float32)
