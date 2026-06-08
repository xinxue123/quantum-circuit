"""
Actor-Critic Agent for ADAPT-VQE circuit optimization.

Supports hetero_mode=True (heterogeneous GNN) and hetero_mode=False (homo ablation).
Identical interface for both — switch via constructor flag.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical

from .gnn import GNNExtractor, build_gnn


# ---------------------------------------------------------------------------
# Small helper blocks
# ---------------------------------------------------------------------------

class TransBias(nn.Module):
    """Attention-gated logit bias: blends base logits with key-query cross-attention."""
    def __init__(self, dim: int, tau_init: float = 2.0, gate_init: float = 0.2):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.ln_q   = nn.LayerNorm(dim)
        self.ln_k   = nn.LayerNorm(dim)
        self.tau    = nn.Parameter(torch.tensor(float(tau_init)))
        self.gate   = nn.Sequential(
            nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1), nn.Sigmoid()
        )
        self._gate0 = gate_init

    def forward(self, query_tbh: torch.Tensor,    # [T, B, H]
                cand_tbkd: torch.Tensor,           # [T, B, K, D]
                base_logits: torch.Tensor,         # [T, B, K]
                valid_mask: Optional[torch.Tensor] = None,
                hist_idx: Optional[torch.Tensor]  = None) -> torch.Tensor:

        Q    = self.ln_q(self.q_proj(query_tbh))         # [T, B, H]
        Kemb = self.ln_k(self.k_proj(cand_tbkd))         # [T, B, K, H]
        bias = torch.einsum("tbh,tbkh->tbk", Q, Kemb) / self.tau.clamp_min(1e-3)

        gate = self.gate(Q).clamp(0.05, 0.95)             # [T, B, 1]
        # Keep the gate learnable. The previous implementation overwrote it
        # with a constant every forward pass, effectively disabling the
        # attention-bias mixture and preventing the model from adapting how
        # much it trusts relation-aware edge scoring.

        logits = (1 - gate) * base_logits + gate * bias

        if valid_mask is not None:
            logits = logits.masked_fill(~valid_mask.bool(), -1e9)

        if hist_idx is not None:
            T, B, K = logits.shape
            keep = (valid_mask.bool().clone()
                    if valid_mask is not None
                    else torch.ones(T, B, K, dtype=torch.bool, device=logits.device))
            hist = hist_idx.long()
            for b in range(B):
                row  = hist[:, b]
                valid_i = row[row >= 0].tolist()
                if self.training:
                    for t in range(T):
                        keep[t, b, valid_i[:t]] = False
                else:
                    keep[:, b, valid_i] = False
            logits = logits.masked_fill(~keep, -1e9)

        return logits


class CardinalityTemp(nn.Module):
    """Adaptive softmax temperature that scales with pool cardinality."""
    def __init__(self, graph_dim: int):
        super().__init__()
        self.log_tau0  = nn.Parameter(torch.tensor(0.0))
        self.gamma_E   = nn.Parameter(torch.tensor(0.0))
        self.g2tau     = nn.Linear(graph_dim, 1, bias=False)
        self.softplus  = nn.Softplus()

    def forward(self, E_TB: torch.Tensor, g_TBH: torch.Tensor) -> torch.Tensor:
        E     = E_TB.clamp_min(1.0).float()
        E_ref = E.mean()
        tau_b = torch.exp(self.log_tau0) * (E / E_ref).pow(self.gamma_E)
        tau_g = self.softplus(self.g2tau(g_TBH)).squeeze(-1)
        return (tau_b + tau_g).clamp_min(1e-3)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent(nn.Module):
    """
    Actor-Critic for VQE ansatz selection.

    Args:
        state_dim:   dimension of the scalar observation (energy, step, …)
        action_dim:  [gate_types, max_qubits, 1]  (1 for angle θ)
        hidden_dim:  base hidden dim (GNN dim = hidden_dim, LSTM dim = hidden_dim)
        hetero_mode: True → HeteroGNN, False → HomoGNN (ablation)
    """

    def __init__(self, state_dim: int, action_dim: List[int],
                 hidden_dim: int = 128, hetero_mode: bool = True):
        super().__init__()
        self.hetero_mode = hetero_mode
        self.hidden_dim  = hidden_dim
        self.state_dim   = state_dim  # store for forward truncation

        gate_dim, _, _ = action_dim
        H = hidden_dim

        # ── GNN encoder ─────────────────────────────────────────────────────
        self.current_graph_encoder = GNNExtractor(
            hidden=H, heads=4, hetero_mode=hetero_mode
        )

        # ── scalar state encoder ─────────────────────────────────────────────
        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, H),
            nn.LayerNorm(H),
            nn.ReLU(),
        )

        # ── gate history encoder ─────────────────────────────────────────────
        self.gate_emb  = nn.Embedding(gate_dim, H)
        self.qubit_enc = nn.Linear(1, H)
        self.phi_enc   = nn.Linear(1, H)
        self.hist_lstm = nn.LSTM(H * 3, H, batch_first=False)   # 3→gate+qubit+phi

        # ── fusion + history LSTM ────────────────────────────────────────────
        self.fuse_proj  = nn.Sequential(
            nn.Linear(H * 3, H * 2),
            nn.LayerNorm(H * 2),
            nn.LeakyReLU(),
            nn.Linear(H * 2, H),
        )
        self.graph_proj = nn.Linear(H, H)
        self.hist_enc   = nn.LSTM(H, H, batch_first=False)

        # ── policy heads ─────────────────────────────────────────────────────
        self.setnorm    = _SetNormEdges()
        self.card_temp  = CardinalityTemp(H)
        self.edge_norm  = nn.LayerNorm(H)
        self.qubit_proj = nn.Linear(H, 1)
        self.edge_state_scorer = nn.Sequential(
            nn.LayerNorm(H * 2),
            nn.Linear(H * 2, H),
            nn.SiLU(),
            nn.Linear(H, 1),
        )
        self.trans_bias = TransBias(H)
        self.gate_head  = nn.Linear(H * 2, gate_dim)

        # ── angle head (μ, log_σ) ────────────────────────────────────────────
        self.angle_head = nn.Sequential(
            nn.Linear(H, H // 2),
            nn.ReLU(),
            nn.Linear(H // 2, 2),      # [μ, log_σ]
        )

        # ── value head ───────────────────────────────────────────────────────
        self.value_head = nn.Sequential(
            nn.Linear(H * 2, H),
            nn.ReLU(),
            nn.Linear(H, 1),
        )

    # ------------------------------------------------------------------
    def encode_graph(self, graph_data):
        """Run GNN and return (edge_dense [B,K,H], g_emb [1,B,H], mask [B,K])."""
        return self.current_graph_encoder(graph_data)

    # ------------------------------------------------------------------
    def forward(
        self,
        normal_state: torch.Tensor,          # [T, B, state_dim]
        hidden_state: Optional[Tuple],       # LSTM (h, c)  or None
        qubit_state:  Optional[Dict],        # dict with 'graph', 'gate_idx', 'wires', 'phi'
        forced_actions: Optional[Dict] = None,
    ) -> Tuple:
        """
        Returns:
            gate_out  : dict(gate_logits [T,B,G], gate_idx [T,B])
            qubit_out : dict(qubit_logits [T,B,K], qubit_indices [T,B,n_wires])
            angle_out : dict(mu [T,B,1], log_sigma [T,B,1])
            h_carry   : hidden for carry path
            h_layer   : hidden for LSTM
        """
        T, B = normal_state.shape[:2]
        dev  = normal_state.device
        H    = self.hidden_dim

        # Handle both under-sized (eval: 2D from env) and over-sized (PPO: 24D) states.
        # Pad the FEATURE dimension only (last dim), not the batch/seq dimensions.
        actual_dim = normal_state.shape[-1]
        if actual_dim < self.state_dim:
            pad_left = self.state_dim - actual_dim
            # Reshape [T,B,F] -> [T,B,1,F] -> pad -> [T,B,1,state_dim] -> squeeze -> [T,B,state_dim]
            _T, _B, _F = normal_state.shape
            normal_state = normal_state.unsqueeze(-2)                           # [T,B,1,F]
            normal_state = F.pad(normal_state, (pad_left, 0), "constant", 0.0) # [T,B,1,state_dim]
            normal_state = normal_state.squeeze(-2)                            # [T,B,state_dim]
        elif actual_dim > self.state_dim:
            # Truncate to last state_dim (keeps graph dynamics for hetero, removes them for homo)
            normal_state = normal_state[..., -self.state_dim:]

        # ── state encoding ────────────────────────────────────────────────
        s_enc = self.state_enc(normal_state)     # [T, B, H]

        # ── graph encoding ────────────────────────────────────────────────
        graph = qubit_state.get("graph") if qubit_state else None
        if graph is not None:
            edges_dense, g_emb, edge_mask = self.encode_graph(graph)
            # edges_dense: [B, K, H];  g_emb: [1, B, H]
            g_enc = self.graph_proj(g_emb)       # [1, B, H]
        else:
            K = 1
            edges_dense = torch.zeros(B, K, H, device=dev)
            edge_mask   = torch.ones(B, K, dtype=torch.bool, device=dev)
            g_enc       = torch.zeros(1, B, H, device=dev)

        # ── history encoding ──────────────────────────────────────────────
        gate_prev  = qubit_state.get("gate_idx",  torch.zeros(T, B, dtype=torch.long, device=dev))
        wires_prev = qubit_state.get("qubit_idx", torch.zeros(T, B, dtype=torch.float, device=dev).unsqueeze(-1))
        phi_prev   = qubit_state.get("phi",        torch.zeros(T, B, 1, device=dev))

        g_e  = self.gate_emb(gate_prev.long())                  # [T, B, H]
        q_e  = self.qubit_enc(wires_prev.float().unsqueeze(-1) if wires_prev.dim() == 2
                               else wires_prev.float())          # [T, B, H]
        p_e  = self.phi_enc(phi_prev.float())                   # [T, B, H]

        hist_in  = torch.cat([g_e, q_e, p_e], dim=-1)          # [T, B, 3H]
        hist_out, h_layer = self.hist_lstm(hist_in, hidden_state)  # [T, B, H]

        # ── fuse: state + graph + history ─────────────────────────────────
        g_rep  = g_enc.expand(T, B, H)
        fused  = self.fuse_proj(torch.cat([s_enc, g_rep, hist_out], dim=-1))  # [T,B,H]

        _, h_carry = self.hist_enc(fused)                       # h_carry for next step

        # ── gate head ─────────────────────────────────────────────────────
        gate_logits = self.gate_head(torch.cat([fused, g_rep], dim=-1))   # [T,B,G]
        gate_idx    = gate_logits.argmax(dim=-1)                           # [T,B]

        # ── qubit head (edge selection) ───────────────────────────────────
        # expand edges to [T, B, K, H]
        K          = edges_dense.size(1)
        ed_expand  = edges_dense.unsqueeze(0).expand(T, -1, -1, -1)       # [T,B,K,H]

        ed_normed  = self.setnorm(
            ed_expand.permute(2,0,1,3),          # [K,T,B,H]
            edge_mask.unsqueeze(0).expand(T,-1,-1)  # [T,B,K]
        ).permute(1,2,0,3)                        # back to [T,B,K,H]
        ed_normed  = self.edge_norm(ed_normed)

        # State-conditioned qubit scoring.  The old base scorer was edge-only,
        # so BC could learn a reasonable global edge preference without adapting
        # enough to the current rollout state.  This scorer gives each candidate
        # edge direct access to the fused state/history/graph context.
        fused_edge = fused.unsqueeze(2).expand(-1, -1, K, -1)
        base_edge_q = self.qubit_proj(ed_normed).squeeze(-1)
        state_edge_q = self.edge_state_scorer(torch.cat([ed_normed, fused_edge], dim=-1)).squeeze(-1)
        base_q = 0.5 * base_edge_q + state_edge_q                   # [T,B,K]
        E_TB    = edge_mask.sum(dim=-1).unsqueeze(0).expand(T,-1).float()  # [T,B]
        tau     = self.card_temp(E_TB, g_rep)                              # [T,B]

        valid_mask_TBK = edge_mask.unsqueeze(0).expand(T,-1,-1)
        hist_idx       = qubit_state.get("edge_hist_idx")  # [T,B] or None

        qubit_logits = self.trans_bias(fused, ed_expand, base_q / tau.unsqueeze(-1),
                                       valid_mask=valid_mask_TBK,
                                       hist_idx=hist_idx)                  # [T,B,K]
        qubit_idx    = qubit_logits.argmax(dim=-1)                         # [T,B]

        # ── angle head ────────────────────────────────────────────────────
        angle_out_raw  = self.angle_head(fused)                            # [T,B,2]
        mu             = angle_out_raw[..., 0:1] * math.pi                 # [T,B,1]
        log_sigma      = angle_out_raw[..., 1:2].clamp(-4, 2)             # [T,B,1]

        # ── value head ────────────────────────────────────────────────────
        value = self.value_head(torch.cat([fused, g_rep], dim=-1))        # [T,B,1]

        gate_out  = {"gate_logits": gate_logits, "gate_idx": gate_idx}
        qubit_out = {"qubit_logits": qubit_logits, "qubit_indices": qubit_idx}
        angle_out_d = {"mu": mu, "log_sigma": log_sigma}

        return gate_out, qubit_out, angle_out_d, value, h_carry, h_layer

    # convenience
    def get_value(self, normal_state, hidden_state, qubit_state):
        with torch.no_grad():
            go, qo, ao, _, hc, hl = self.forward(normal_state, hidden_state, qubit_state)
        H = self.hidden_dim
        dev  = normal_state.device
        T, B = normal_state.shape[:2]
        g_enc = torch.zeros(1, B, H, device=dev)
        if qubit_state and qubit_state.get("graph") is not None:
            _, g_emb, _ = self.encode_graph(qubit_state["graph"])
            g_enc = self.graph_proj(g_emb)
        fused = self.fuse_proj(
            torch.cat([self.state_enc(normal_state),
                       g_enc.expand(T,B,H),
                       self.hist_lstm(
                           torch.cat([
                               self.gate_emb(qubit_state.get("gate_idx",
                                   torch.zeros(T,B,dtype=torch.long,device=dev))),
                               self.qubit_enc(torch.zeros(T,B,1,device=dev)),
                               self.phi_enc(torch.zeros(T,B,1,device=dev)),
                           ], dim=-1), hidden_state
                       )[0]], dim=-1)
        )
        return self.value_head(torch.cat([fused, g_enc.expand(T,B,H)], dim=-1))


class Critic(nn.Module):
    """Separate value network (used in PPO for shared vs separate param)."""
    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        H = hidden_dim
        self.state_dim = state_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, H), nn.ReLU(),
            nn.Linear(H, H),         nn.ReLU(),
            nn.Linear(H, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match the actor's scalar-state handling. The PPO rollout builds an
        # over-sized state (8 base features + variable graph-dynamics dims),
        # but the critic depends only on the canonical scalar observation.
        # Truncate/pad the LAST dim to state_dim so the critic is molecule-
        # agnostic and consistent with the actor's state_enc input.
        d = x.shape[-1]
        if d > self.state_dim:
            x = x[..., -self.state_dim:]
        elif d < self.state_dim:
            x = F.pad(x, (self.state_dim - d, 0), "constant", 0.0)
        return self.net(x)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

class _SetNormEdges(nn.Module):
    """Set-wise normalisation over K edges; x: [K,T,B,H] → [K,T,B,H]."""
    def __init__(self, eps: float = 1e-5):
        super().__init__(); self.eps = eps

    def forward(self, x_KTBH: torch.Tensor, mask_TBK: torch.Tensor) -> torch.Tensor:
        x = x_KTBH.permute(1, 2, 0, 3)            # [T,B,K,H]
        m = mask_TBK.float().unsqueeze(-1)          # [T,B,K,1]
        n = m.sum(2, keepdim=True).clamp_min(1.0)
        mean = (x * m).sum(2, keepdim=True) / n
        var  = ((x - mean)**2 * m).sum(2, keepdim=True) / n
        x = (x - mean) / (var.sqrt() + self.eps)
        return x.permute(2, 0, 1, 3)               # [K,T,B,H]
