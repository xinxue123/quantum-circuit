"""
PPO Trainer — fine-tunes a BC-pre-trained Agent on VQE environments.

Algorithm: Proximal Policy Optimization (clipped surrogate + value loss).
Supports training on multiple molecules simultaneously via round-robin rollout.
"""

from __future__ import annotations

import json
import logging
import time
import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import UninitializedParameter
from torch.optim import Adam
from torch_geometric.data import Batch as PyGBatch

from training.bc_trainer import precompute_mol_graph
from training.state_features import build_online_state_features, append_graph_dynamics_from_graph

logger = logging.getLogger(__name__)

# PPO hyperparameters
GAMMA       = 0.99
LAMBDA_GAE  = 0.95
CLIP_EPS    = 0.10
K_EPOCH     = 1
ENTROPY_C   = 0.0    # disabled: edge-space entropy was flattening BC policy
VALUE_C     = 0.5
MAX_GRAD    = 1.0
KL_C        = 1.0    # KL anchor to frozen BC reference (prevents drift from near-optimal BC)

# Actor modules to keep trainable during PPO when freezing the BC backbone.
ANGLE_ONLY_HEAD_KEYWORDS = (
    "angle_head",
)

DISCRETE_HEAD_KEYWORDS = (
    "gate_head",
    "qubit_proj",
    "edge_state_scorer",
    "trans_bias",
    "edge_norm",
    "card_temp",
)

BACKBONE_FREEZE_KEYWORDS = (
    "paiNN",
    "priori_embed",
    "normal_state_encoder",
    "gate_encoder",
    "qubit_encoder",
    "qubit_pipe",
    "phi",
    "x_down_proj",
    "current_graph_encoder",
    "history_encoder",
    "history_down",
    "graph_proj",
    "graph_info_norm",
    "setnorm_edges",
)


def configure_actor_trainability(agent: nn.Module, freeze_backbone: bool = True, train_mode: str = "angle_only") -> List[str]:
    """Freeze PPO backbone params by name, optionally keeping only angle or discrete+angle heads trainable."""
    trainable_names: List[str] = []
    if train_mode == "angle_only":
        trainable_keywords = ANGLE_ONLY_HEAD_KEYWORDS
        use_keyword_filter = True
    elif train_mode == "heads":
        trainable_keywords = ANGLE_ONLY_HEAD_KEYWORDS + DISCRETE_HEAD_KEYWORDS
        use_keyword_filter = True
    else:
        trainable_keywords = tuple()
        use_keyword_filter = False
    for name, param in agent.named_parameters():
        if freeze_backbone and use_keyword_filter:
            keep_trainable = any(key in name for key in trainable_keywords)
            param.requires_grad_(keep_trainable)
            if keep_trainable:
                trainable_names.append(name)
        else:
            param.requires_grad_(True)
            trainable_names.append(name)
    return trainable_names


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """Stores one episode's transitions for a single molecule."""
    def __init__(self, mol: str):
        self.mol = mol
        self.states:      List[torch.Tensor] = []
        self.gate_logits: List[torch.Tensor] = []
        self.q_logits:    List[torch.Tensor] = []
        self.angle_mu:    List[float]        = []
        self.angle_log_sigma: List[float]    = []
        self.gate_acts:   List[int]          = []
        self.edge_acts:   List[int]          = []
        self.phi_acts:    List[float]        = []
        self.rewards:     List[float]        = []
        self.normalized_rewards: List[float] = []
        self.values:      List[float]        = []
        self.dones:       List[bool]         = []
        self.graphs:      List               = []

    def add(self, state, gate_logit, q_logit, angle_mu, angle_log_sigma,
            gate_a, edge_a, phi_a, reward, value, done, graph):
        self.states.append(state)
        self.gate_logits.append(gate_logit)
        self.q_logits.append(q_logit)
        self.angle_mu.append(float(angle_mu))
        self.angle_log_sigma.append(float(angle_log_sigma))
        self.gate_acts.append(gate_a)
        self.edge_acts.append(edge_a)
        self.phi_acts.append(phi_a)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.graphs.append(graph)

    def compute_returns(self, last_value: float = 0.0, use_normalized_rewards: bool = False) -> Tuple[List[float], List[float]]:
        """GAE-λ returns and advantages."""
        returns, advs = [], []
        gae  = 0.0
        Vt1  = last_value
        rewards = self.normalized_rewards if (use_normalized_rewards and self.normalized_rewards) else self.rewards
        for t in reversed(range(len(rewards))):
            mask  = 0.0 if self.dones[t] else 1.0
            delta = rewards[t] + GAMMA * Vt1 * mask - self.values[t]
            gae   = delta + GAMMA * LAMBDA_GAE * mask * gae
            Vt1   = self.values[t]
            returns.insert(0, gae + self.values[t])
            advs.insert(0,   gae)
        return returns, advs


# ---------------------------------------------------------------------------
# PPO Trainer
# ---------------------------------------------------------------------------

class PPOTrainer:
    """
    PPO fine-tuner for ADAPT-VQE policy.

    Args:
        agent:         Agent (pre-trained with BC)
        env_factory:   callable(mol_name) → gym environment
        molecules:     list of molecule names to train on
        device:        torch device string
        lr:            learning rate
        max_cycles:    number of training cycles (each cycle = one rollout per mol)
        max_steps:     max episode length
        eval_interval: evaluate every N cycles
    """

    def __init__(
        self,
        agent:       nn.Module,
        env_factory,
        molecules:   List[str],
        device:      str = "cpu",
        lr:          float = 5e-5,
        max_cycles:  int  = 50,
        critic       = None,
        max_steps:   int  = 15,
        eval_interval: int = 5,
        save_path:   Optional[str] = None,
        ham_graphs: Optional[Dict] = None,
        freeze_backbone: bool = True,
        eval_molecules: Optional[List[str]] = None,
        eval_episodes: int = 1,
        normalize_rewards: bool = False,
        use_halfstep_guidance: bool = False,
        halfstep_topk: int = 0,
        halfstep_guidance_weight: float = 0.1,
        train_mode: str = "angle_only",
        discrete_action_strategy: str = "argmax",
        angle_exploration_scale: float = 0.25,
        ppo_reward_mode: str = "env",
    ):
        self.agent       = agent.to(device)
        self.env_factory = env_factory
        self.molecules   = molecules
        self.device      = torch.device(device)
        self.max_cycles  = max_cycles
        self.max_steps   = max_steps
        self.eval_interval = eval_interval
        self.save_path   = save_path
        self.freeze_backbone = freeze_backbone
        self.eval_molecules = list(eval_molecules or molecules)
        self.eval_episodes = eval_episodes
        self.normalize_rewards = normalize_rewards
        self.use_halfstep_guidance = use_halfstep_guidance
        self.halfstep_topk = int(halfstep_topk)
        self.halfstep_guidance_weight = float(halfstep_guidance_weight)
        self.train_mode = str(train_mode)
        self.discrete_action_strategy = str(discrete_action_strategy)
        self.angle_exploration_scale = float(angle_exploration_scale)
        self.ppo_reward_mode = str(ppo_reward_mode)

        self.critic = critic
        self.trainable_actor_names = configure_actor_trainability(
            self.agent,
            freeze_backbone=freeze_backbone,
            train_mode=self.train_mode,
        )
        actor_params = [p for p in agent.parameters() if p.requires_grad]
        self.actor_optimizer  = Adam(actor_params, lr=lr)
        self.optimizer = self.actor_optimizer
        self.critic_optimizer = (Adam(critic.parameters(), lr=1e-4)
                                 if critic is not None else None)
        self._envs: Dict = {}
        self._graph_batch_cache: Dict[tuple, object] = {}
        self.reward_stats: Dict[str, Dict[str, float]] = {}
        # Precompute Hamiltonian graphs for consistent features (matching BC training)
        self._ham_graphs: Dict = dict(ham_graphs or {})
        if not self._ham_graphs:
            for mol in molecules:
                g = precompute_mol_graph(mol)
                if g is not None:
                    self._ham_graphs[mol] = g
        # Frozen reference policy (BC) for KL anchoring during PPO
        self.ref_agent = copy.deepcopy(self.agent).to(device).eval()
        for _rp in self.ref_agent.parameters():
            if isinstance(_rp, UninitializedParameter):
                continue
            _rp.requires_grad_(False)

    @staticmethod
    def _sanitize_graph(graph):
        if graph is None:
            return None
        import copy as _cp
        g2 = _cp.copy(graph)
        ek = ("occ_pair", "to", "virt_pair")
        try:
            for attr in list(g2[ek]._mapping.keys()):
                if not hasattr(g2[ek]._mapping[attr], "dtype"):
                    try:
                        del g2[ek]._mapping[attr]
                    except Exception:
                        pass
        except Exception:
            pass
        return g2

    def _graph_for_device(self, mol: str):
        graph = self._ham_graphs.get(mol)
        if graph is None:
            return None
        key = (mol, str(self.device), "single")
        cached = self._graph_batch_cache.get(key)
        if cached is None:
            cached = self._sanitize_graph(graph).to(self.device)
            self._graph_batch_cache[key] = cached
        return cached

    def _batched_graph_for_mol(self, mol: str, batch_size: int):
        graph = self._ham_graphs.get(mol)
        if graph is None:
            return None
        key = (mol, str(self.device), batch_size)
        cached = self._graph_batch_cache.get(key)
        if cached is None:
            base_graph = self._sanitize_graph(graph)
            cached = PyGBatch.from_data_list([base_graph] * batch_size).to(self.device)
            self._graph_batch_cache[key] = cached
        return cached

    # ------------------------------------------------------------------
    def _get_env(self, mol: str):
        if mol not in self._envs:
            self._envs[mol] = self.env_factory(mol)
        return self._envs[mol]

    def _update_reward_stats(self, mol: str, rewards: List[float]):
        if not rewards:
            return
        arr = np.asarray(rewards, dtype=float)
        mean = float(arr.mean())
        std = float(arr.std())
        self.reward_stats[mol] = {
            "mean": mean,
            "std": std if std > 1e-8 else 1.0,
        }

    def _normalize_rewards(self, mol: str, rewards: List[float]) -> List[float]:
        if not rewards:
            return []
        stats = self.reward_stats.get(mol)
        if not stats:
            self._update_reward_stats(mol, rewards)
            stats = self.reward_stats[mol]
        mean = stats["mean"]
        std = stats["std"]
        return [float((r - mean) / std) for r in rewards]

    def _halfstep_guidance_score(self, env, gate_idx: int, edge_idx: int, phi_val: float) -> float:
        try:
            info = env.half_step((int(gate_idx), int(edge_idx), [float(phi_val)]))
            arr = np.asarray(info, dtype=float).reshape(-1)
            if arr.size < 4:
                return 0.0
            grad0 = abs(float(arr[1]))
            final_theta = float(arr[-2])
            final_grad = abs(float(arr[-1]))
            local_drop = grad0 - final_grad
            return grad0 + 0.5 * local_drop + 0.1 * abs(final_theta)
        except Exception as exc:
            logger.debug("half_step guidance failed: %s", exc)
            return 0.0

    def _guided_edge_action(self, env, gate_idx: int, q_logits: torch.Tensor, mu: float) -> int:
        if (not self.use_halfstep_guidance) or self.halfstep_topk <= 1:
            if self.discrete_action_strategy == "argmax":
                return int(torch.argmax(q_logits).item())
            q_probs = torch.softmax(q_logits, dim=-1)
            return int(torch.multinomial(q_probs, 1).item())
        k = min(int(self.halfstep_topk), int(q_logits.numel()))
        top_vals, top_idx = torch.topk(q_logits, k=k, dim=-1)
        guided_scores = []
        for logit_val, edge_idx in zip(top_vals.tolist(), top_idx.tolist()):
            guide = self._halfstep_guidance_score(env, int(gate_idx), int(edge_idx), float(mu))
            guided_scores.append(float(logit_val) + self.halfstep_guidance_weight * guide)
        best_local = int(np.argmax(guided_scores))
        return int(top_idx[best_local].item())

    def _select_gate_action(self, gate_logits: torch.Tensor) -> int:
        if self.discrete_action_strategy == "argmax":
            return int(torch.argmax(gate_logits).item())
        gate_probs = torch.softmax(gate_logits, dim=-1)
        return int(torch.multinomial(gate_probs, 1).item())

    # ------------------------------------------------------------------
    def _collect_rollout(self, mol: str) -> RolloutBuffer:
        """Run one episode and collect transitions.
        BC-consistent: static Hamiltonian graph, zero action history, no recurrence,
        so that _ppo_update reproduces identical log-probs (valid PPO ratios)."""
        env    = self._get_env(mol)
        buf    = RolloutBuffer(mol)
        agent  = self.agent
        dev    = self.device
        agent.eval()
        eg = self._graph_for_device(mol)
        reset_out = env.reset()
        if isinstance(reset_out, tuple):
            state, obs = reset_out
        else:
            state, obs = reset_out, {}
        done = False
        prev_reward = 0.0
        for step_idx in range(self.max_steps):
            if done:
                break
            state_8d = build_online_state_features(
                env,
                raw_state=state,
                step_num=step_idx,
                max_steps=self.max_steps,
                prev_reward=prev_reward,
            )
            graph_dyn = append_graph_dynamics_from_graph(eg)
            if graph_dyn.size > 0:
                state_8d = np.concatenate([state_8d, graph_dyn])
            state_t = torch.FloatTensor(state_8d).unsqueeze(0).unsqueeze(0).to(dev)
            qstate = {
                "graph":     eg,
                "gate_idx":  torch.zeros(1, 1, dtype=torch.long,  device=dev),
                "qubit_idx": torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
                "phi":       torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
            }
            with torch.no_grad():
                go, qo, ao, value_t, _, _ = agent(state_t, None, qstate)
                gate_logits = go["gate_logits"][0, 0]
                q_logits    = qo["qubit_logits"][0, 0]
                mu          = ao["mu"][0, 0, 0].item()
                log_sigma   = ao["log_sigma"][0, 0, 0].item()
                sigma       = max(np.exp(log_sigma) * max(self.angle_exploration_scale, 1e-4), 0.005)
                gate_a     = self._select_gate_action(gate_logits)
                edge_a     = self._guided_edge_action(env, int(gate_a), q_logits, float(mu))
                phi_a      = float(np.random.normal(mu, sigma))
                if self.critic is not None:
                    value = self.critic(state_t.squeeze().unsqueeze(0)).item()
                elif value_t is not None:
                    value = value_t[0, 0, 0].item()
                else:
                    value = 0.0
            action = (gate_a, edge_a, [phi_a])
            next_state, reward, done, info = env.step(action)
            obs = info if isinstance(info, dict) else {}
            buf.add(
                state_t.squeeze(), gate_logits.detach(), q_logits.detach(),
                mu, log_sigma, gate_a, edge_a, phi_a, float(reward), value,
                bool(done), eg
            )
            prev_reward = float(reward) if not done else prev_reward
            state = next_state
        if self.ppo_reward_mode in {"final_improvement", "terminal_improvement"} and buf.rewards:
            final_improvement = float(getattr(env, "basic_energy", 0.0) - getattr(env, "energy", 0.0))
            buf.rewards = [0.0 for _ in buf.rewards]
            buf.rewards[-1] = final_improvement
        self._update_reward_stats(mol, buf.rewards)
        if self.normalize_rewards:
            buf.normalized_rewards = self._normalize_rewards(mol, buf.rewards)
        else:
            buf.normalized_rewards = list(buf.rewards)
        return buf
    # ------------------------------------------------------------------
    def _ppo_update(self, buffers: List[RolloutBuffer]) -> Dict[str, float]:
        """Run K_EPOCH PPO updates over collected transitions."""
        agent  = self.agent
        dev    = self.device
        agent.train()

        # flatten all transitions
        all_states      = []
        all_gate_old    = []
        all_q_old       = []
        all_gate_a      = []
        all_edge_a      = []
        all_phi_a       = []
        all_angle_mu    = []
        all_angle_log_sigma = []
        all_returns     = []
        all_advs        = []
        all_graphs      = []

        for buf in buffers:
            rets, advs = buf.compute_returns(use_normalized_rewards=True)
            for t in range(len(buf.states)):
                all_states.append(buf.states[t])
                all_gate_old.append(buf.gate_logits[t])
                all_q_old.append(buf.q_logits[t])
                all_gate_a.append(buf.gate_acts[t])
                all_edge_a.append(buf.edge_acts[t])
                all_phi_a.append(buf.phi_acts[t])
                all_angle_mu.append(buf.angle_mu[t])
                all_angle_log_sigma.append(buf.angle_log_sigma[t])
                all_returns.append(rets[t])
                all_advs.append(advs[t])
                all_graphs.append(buf.graphs[t])

        if not all_states:
            return {"pg_loss": 0.0, "v_loss": 0.0, "ent": 0.0}

        ret_t = torch.FloatTensor(all_returns).to(dev)

        total_pg = total_vl = total_ent = 0.0
        count = 0

        # Critic: single batched update
        v_loss_val = 0.0
        if self.critic is not None and self.critic_optimizer is not None:
            states_b = torch.stack(all_states).to(dev)
            v_pred   = self.critic(states_b).squeeze(-1)
            v_loss   = F.mse_loss(v_pred, ret_t.detach())
            self.critic_optimizer.zero_grad()
            v_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD)
            self.critic_optimizer.step()
            v_loss_val = v_loss.item()

        for _ in range(K_EPOCH):
            for buf in buffers:
                if not buf.states:
                    continue
                B = len(buf.states)
                state_t = torch.stack(buf.states).to(dev).unsqueeze(0)
                qstate  = {
                    "graph":     self._batched_graph_for_mol(buf.mol, B),
                    "gate_idx":  torch.zeros(1, B, dtype=torch.long, device=dev),
                    "qubit_idx": torch.zeros(1, B, 1, dtype=torch.float, device=dev),
                    "phi":       torch.zeros(1, B, 1, dtype=torch.float, device=dev),
                }
                gate_a_t = torch.tensor(buf.gate_acts, dtype=torch.long, device=dev)
                edge_a_t = torch.tensor(buf.edge_acts, dtype=torch.long, device=dev)
                _, advs = buf.compute_returns(use_normalized_rewards=True)
                adv_buf = torch.tensor(advs, dtype=torch.float, device=dev)
                if adv_buf.numel() > 1:
                    adv_buf = (adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)

                old_gate_logits = torch.stack(buf.gate_logits).to(dev)
                old_q_logits = torch.stack(buf.q_logits).to(dev)
                phi_a_t = torch.tensor(buf.phi_acts, dtype=torch.float, device=dev)
                old_mu_t = torch.tensor(buf.angle_mu, dtype=torch.float, device=dev)
                old_log_sigma_t = torch.tensor(buf.angle_log_sigma, dtype=torch.float, device=dev)
                eff_old_log_sigma_t = old_log_sigma_t + float(np.log(max(self.angle_exploration_scale, 1e-4)))
                gate_old_lp_buf = F.log_softmax(old_gate_logits, dim=-1).gather(1, gate_a_t.unsqueeze(1)).squeeze(1).detach()
                edge_idx_old = edge_a_t.clamp_max(old_q_logits.size(-1) - 1)
                q_old_lp_buf = F.log_softmax(old_q_logits, dim=-1).gather(1, edge_idx_old.unsqueeze(1)).squeeze(1).detach()
                old_angle_dist = torch.distributions.Normal(old_mu_t, eff_old_log_sigma_t.exp())
                angle_old_lp_buf = old_angle_dist.log_prob(phi_a_t).detach()

                go, qo, ao, _, _, _ = agent(state_t, None, qstate)
                g_logits = go["gate_logits"][0]
                q_logits = qo["qubit_logits"][0]
                mu_t = ao["mu"][0].squeeze(-1)
                log_sigma_t = ao["log_sigma"][0].squeeze(-1)
                eff_log_sigma_t = log_sigma_t + float(np.log(max(self.angle_exploration_scale, 1e-4)))

                g_lp = F.log_softmax(g_logits, dim=-1).gather(1, gate_a_t.unsqueeze(1)).squeeze(1)
                edge_idx = edge_a_t.clamp_max(q_logits.size(-1) - 1)
                q_lp = F.log_softmax(q_logits, dim=-1).gather(1, edge_idx.unsqueeze(1)).squeeze(1)
                angle_dist = torch.distributions.Normal(mu_t, eff_log_sigma_t.exp())
                angle_lp = angle_dist.log_prob(phi_a_t)
                if self.train_mode == "angle_only":
                    new_lp = angle_lp
                    old_lp = angle_old_lp_buf
                else:
                    new_lp = g_lp + q_lp + angle_lp
                    old_lp = gate_old_lp_buf + q_old_lp_buf + angle_old_lp_buf
                ratio  = (new_lp - old_lp).exp()
                clip_r = ratio.clamp(1 - CLIP_EPS, 1 + CLIP_EPS)
                pg_loss = -torch.min(ratio * adv_buf, clip_r * adv_buf).mean()

                g_probs = g_logits.softmax(-1).clamp_min(1e-9)
                q_probs = q_logits.softmax(-1).clamp_min(1e-9)
                ent = (-(g_probs * g_probs.log()).sum(dim=-1) + -(q_probs * q_probs.log()).sum(dim=-1)).mean()

                with torch.no_grad():
                    rgo, rqo, _, _, _, _ = self.ref_agent(state_t, None, qstate)
                    rg_lp = F.log_softmax(rgo["gate_logits"][0], dim=-1)
                    rq_lp = F.log_softmax(rqo["qubit_logits"][0], dim=-1)
                kl_ref = ((g_probs * (g_probs.log() - rg_lp)).sum(dim=-1) + (q_probs * (q_probs.log() - rq_lp)).sum(dim=-1)).mean()
                loss = pg_loss - ENTROPY_C * ent + KL_C * kl_ref

                if not torch.isfinite(loss):
                    continue
                self.optimizer.zero_grad()
                loss.backward()
                _had_nan = False
                for _p in agent.parameters():
                    if _p.grad is not None and not torch.isfinite(_p.grad).all():
                        _p.grad.data.zero_(); _had_nan = True
                nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD)
                self.optimizer.step()
                if _had_nan:
                    continue

                total_pg += pg_loss.item()
                total_ent += ent.item()
                count += 1

        n = max(count, 1)
        return {"pg_loss": total_pg/n, "v_loss": v_loss_val, "ent": total_ent/n}

    def _evaluate_current_policy(self, molecules: Optional[List[str]] = None, n_eps: Optional[int] = None) -> float:
        """Deterministic lightweight validation score for checkpoint selection (final energy improvement)."""
        eval_mols = list(molecules or self.eval_molecules)
        episodes = int(n_eps or self.eval_episodes)
        if not eval_mols:
            return 0.0
        agent = self.agent
        dev = self.device
        prev_mode = agent.training
        agent.eval()
        improvements: List[float] = []
        with torch.no_grad():
            for mol in eval_mols:
                eg = self._graph_for_device(mol)
                for _ in range(max(episodes, 1)):
                    env = self._get_env(mol)
                    reset_out = env.reset()
                    if isinstance(reset_out, tuple):
                        state, _obs = reset_out
                    else:
                        state, _obs = reset_out, {}
                    done = False
                    prev_reward = 0.0
                    for _step in range(self.max_steps):
                        if done:
                            break
                        state_8d = build_online_state_features(
                            env,
                            raw_state=state,
                            step_num=_step,
                            max_steps=self.max_steps,
                            prev_reward=prev_reward,
                        )
                        graph_dyn = append_graph_dynamics_from_graph(eg)
                        state_vec = np.concatenate([state_8d, graph_dyn]).astype(np.float32, copy=False)
                        state_t = torch.FloatTensor(state_vec).unsqueeze(0).unsqueeze(0).to(dev)
                        qstate = {
                            "graph": eg,
                            "gate_idx": torch.zeros(1, 1, dtype=torch.long, device=dev),
                            "qubit_idx": torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
                            "phi": torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
                        }
                        go, qo, ao, *_ = agent(state_t, None, qstate)
                        gate_logits = go["gate_logits"][0, 0]
                        q_logits = qo["qubit_logits"][0, 0]
                        mu = ao["mu"][0, 0, 0].item()
                        gate_a = int(torch.argmax(gate_logits).item())
                        edge_a = int(torch.argmax(q_logits).item())
                        next_state, reward, done, info = env.step((gate_a, edge_a, [float(mu)]))
                        prev_reward = float(reward)
                        state = next_state
                    improvements.append(float(getattr(env, "basic_energy", 0.0) - getattr(env, "energy", 0.0)))
        agent.train(prev_mode)
        return float(np.mean(improvements)) if improvements else 0.0

    # ------------------------------------------------------------------
    def train(self) -> Dict[str, List]:
        history: Dict[str, List] = {"cycle": [], "pg_loss": [], "ent": [], "mol_rewards": {}, "eval_mean_reward": []}

        for mol in self.molecules:
            history["mol_rewards"][mol] = []

        best_reward = -1e9
        t0 = time.time()

        for cycle in range(1, self.max_cycles + 1):
            buffers = []
            cycle_rewards: Dict[str, float] = {}

            for mol in self.molecules:
                try:
                    buf = self._collect_rollout(mol)
                    buffers.append(buf)
                    cycle_rewards[mol] = float(np.mean(buf.rewards)) if buf.rewards else 0.0
                    history["mol_rewards"][mol].append(cycle_rewards[mol])
                except Exception as e:
                    logger.warning(f"  Rollout failed for {mol}: {e}")
                    cycle_rewards[mol] = 0.0

            metrics = self._ppo_update(buffers)
            history["cycle"].append(cycle)
            history["pg_loss"].append(metrics["pg_loss"])
            history["ent"].append(metrics["ent"])

            mean_r = np.mean(list(cycle_rewards.values())) if cycle_rewards else 0.0
            eval_mean_r = None
            if cycle % max(self.eval_interval, 1) == 0:
                eval_mean_r = self._evaluate_current_policy()
            history["eval_mean_reward"].append(eval_mean_r)
            elapsed = time.time() - t0
            logger.info(
                f"[PPO] cycle {cycle}/{self.max_cycles}  "
                f"pg={metrics['pg_loss']:.4f}  ent={metrics['ent']:.4f}  "
                f"mean_reward={mean_r:.4f}  "
                f"eval_mean_reward={(eval_mean_r if eval_mean_r is not None else float('nan')):.4f}  t={elapsed:.0f}s"
            )

            # validation-based checkpoint selection
            score = eval_mean_r if eval_mean_r is not None else mean_r
            if self.save_path and score > best_reward:
                best_reward = score
                p = Path(self.save_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.agent.state_dict(), str(p))
                logger.info(f"  Best validation score {best_reward:.4f} → saved {p}")

        # always save the final model so eval can use the last weights
        if self.save_path:
            p = Path(self.save_path)
            final_p = p.with_name(f"{p.stem}_final{p.suffix}")
            final_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.agent.state_dict(), str(final_p))
            logger.info(f"  Final model saved → {final_p}")

        return history
