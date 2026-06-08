"""
GNN modules for ADAPT-VQE circuit optimization.

Two modes for ablation study:
  - HeteroGNN (hetero_mode=True):  3 node types (orb / occ_pair / virt_pair),
                                    HeteroConv + GATv2Conv, edge-attr unified.
  - HomoGNN   (hetero_mode=False): single node type, standard GATv2Conv,
                                    node-type one-hot encoded as extra feature.

Both share the same output interface:
  (edge_features [E, hidden], graph_emb [1, 1, hidden], edge_batch [E])
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData, Data
from torch_geometric.nn import (
    GATv2Conv, HeteroConv, SAGEConv, Linear,
    global_mean_pool, global_add_pool,
)
from torch_geometric.utils import to_dense_batch

EDGE_DIM = 5          # unified edge feature dim after adapter
LAP_K    = 8          # Laplacian positional-encoding dims
ORB_FEAT_DIM = 10     # orb.x dim: [z_w(1) + corr_w(1) + LapPE(8)] = 10
ORB_FEAT_DIM_BIAS = 11  # orb.x dim after precompute_mol_graph prepends occ_col


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

class EdgeAttrAdapter(nn.Module):
    """Project edge attributes from in_dim -> out_dim (fixed, no lazy init)."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.lin = nn.Linear(in_dim, out_dim)
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if x is None:
            return None
        # Handle under-sized input (e.g., occ2virt edge_attr = 1D in eval path but 5D in bc path)
        if x.shape[-1] < self.in_dim:
            pad = self.in_dim - x.shape[-1]
            x = F.pad(x, (0, pad))   # pad right side
        elif x.shape[-1] > self.in_dim:
            x = x[..., :self.in_dim]  # truncate
        return self.lin(x)


# ---------------------------------------------------------------------------
# Hetero GNN  (full model, 3 node types)
# ---------------------------------------------------------------------------

class HeteroGNN(nn.Module):
    """
    Three-layer heterogeneous GATv2 operating on HeteroData with
    node types {orb, occ_pair, virt_pair}.
    Improvement over original: 3 GNN layers, residual + LayerNorm each.
    """

    def __init__(self, hidden: int = 128, heads: int = 4,
                 edge_dim: int = EDGE_DIM, pool_type: str = "orb"):
        super().__init__()
        self.hidden   = hidden
        self.heads    = heads
        self.edge_dim = edge_dim
        self.pool_type = pool_type
        h = hidden * heads

        # ── initial linear projections ──────────────────────────────────────
        # orb.x from create_static_graph_structure: [z_w, corr_w, LapPE(8)] = 10D
        # But precompute_mol_graph prepends 1-col occ indicator → 11D
        # Use 11D with adaptive padding for 10D input
        self.orb_lin  = Linear(ORB_FEAT_DIM_BIAS, h)
        self.occ_agg  = SAGEConv(-1, h, aggr="mean")
        self.virt_agg = SAGEConv(-1, h, aggr="mean")

        # ── edge adapters ────────────────────────────────────────────────────
        # occ→virt edge_attr is padded to 5 (see bc_trainer.py); orb-couple is 1
        self.ea_occ2virt = EdgeAttrAdapter(5, edge_dim)
        self.ea_orb2orb  = EdgeAttrAdapter(1, edge_dim)

        # helper to build per-layer HeteroConv
        def _make_conv(in_ch: int, first: bool = False) -> HeteroConv:
            ic = -1 if first else in_ch
            base = {
                ("occ_pair", "to",     "virt_pair"): GATv2Conv(
                    ic, hidden, heads=heads, add_self_loops=False,
                    edge_dim=edge_dim),
                ("orb",      "couple", "orb"):       GATv2Conv(
                    ic, hidden, heads=heads, add_self_loops=False,
                    edge_dim=edge_dim),
            }
            for rel in [
                ("orb",      "member",     "occ_pair"),
                ("orb",      "member",     "virt_pair"),
                ("occ_pair", "rev_member", "orb"),
                ("virt_pair","rev_member", "orb"),
            ]:
                base[rel] = GATv2Conv(ic, hidden, heads=heads,
                                      add_self_loops=False)
            return HeteroConv(base, aggr="sum")

        self.convs = nn.ModuleList([
            _make_conv(h, first=True),
            _make_conv(h),
            _make_conv(h),
        ])
        self.norms = nn.ModuleList([
            nn.ModuleDict({k: nn.LayerNorm(h)
                           for k in ("orb", "occ_pair", "virt_pair")})
            for _ in range(3)
        ])

        # ── output projection ────────────────────────────────────────────────
        self.out_proj = nn.ModuleDict({
            k: nn.Linear(h, hidden) for k in ("orb", "occ_pair", "virt_pair")
        })

        # ── decoder (edge-level / excitation-pair representation) ───────────
        dec_in = 4 * hidden + edge_dim + 4
        self.decoder = nn.Sequential(
            nn.LayerNorm(dec_in),
            nn.Linear(dec_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )

    # ------------------------------------------------------------------
    def forward(self, data: HeteroData):
        xd  = data.x_dict
        eid = data.edge_index_dict
        ead = dict(data.edge_attr_dict)   # mutable copy

        # ── adaptive orb node features (10D from env, 11D from precompute_mol_graph) ──
        orb_x = xd["orb"]
        if orb_x.shape[-1] < ORB_FEAT_DIM_BIAS:
            orb_x = F.pad(orb_x, (0, ORB_FEAT_DIM_BIAS - orb_x.shape[-1]))
        elif orb_x.shape[-1] > ORB_FEAT_DIM_BIAS:
            orb_x = orb_x[..., :ORB_FEAT_DIM_BIAS]

        # adapt edge attrs
        key_cv = ("occ_pair", "to", "virt_pair")
        key_oo = ("orb", "couple", "orb")
        if key_cv in ead and ead[key_cv] is not None:
            ead[key_cv] = self.ea_occ2virt(ead[key_cv])
        if key_oo in ead and ead[key_oo] is not None:
            ead[key_oo] = self.ea_orb2orb(ead[key_oo])

        # initial embeddings (use padded orb_x, not raw xd["orb"])
        orb_e = self.orb_lin(orb_x)
        dev   = orb_e.device

        occ_e = self.occ_agg(
            (orb_e, torch.zeros(data["occ_pair"].num_nodes, orb_e.size(1), device=dev)),
            eid[("orb", "member", "occ_pair")]
        )
        virt_e = self.virt_agg(
            (orb_e, torch.zeros(data["virt_pair"].num_nodes, orb_e.size(1), device=dev)),
            eid[("orb", "member", "virt_pair")]
        )

        cur = {"orb": orb_e, "occ_pair": occ_e, "virt_pair": virt_e}

        # 3-layer message passing with residual + norm
        for conv, norm in zip(self.convs, self.norms):
            nxt = conv(cur, eid, ead)
            cur = {
                k: norm[k](nxt[k] + cur[k]).relu()
                for k in cur if k in nxt
            }
            # Stop NaN propagation: NaN in GATv2 attention (isolated nodes, empty edge types)
            cur = {k: torch.nan_to_num(v, nan=0.0, posinf=1.0, neginf=-1.0) for k, v in cur.items()}

        # output projection
        out = {k: self.out_proj[k](v) for k, v in cur.items()}

        # ── decoder ─────────────────────────────────────────────────────────
        src, dst = eid[key_cv]
        ea = ead[key_cv]                        # [E, edge_dim]

        # four orbital-orbital expectations
        oo_ei   = eid[key_oo]
        oo_attr = ead[key_oo]                   # [E_oo, edge_dim]
        oo_map  = {}
        for k, (i, j) in enumerate(zip(oo_ei[0].tolist(), oo_ei[1].tolist())):
            kk = (min(i,j), max(i,j))
            oo_map[kk] = k

        E  = src.size(0)
        four = torch.zeros(E, 4, device=dev)
        occ_p_rows  = data["occ_pair"].pairs.shape[0]
        virt_p_rows = data["virt_pair"].pairs.shape[0]
        for e in range(E):
            si, di = int(src[e]), int(dst[e])
            if si >= occ_p_rows or di >= virt_p_rows:
                continue
            r, s = int(data["occ_pair"].pairs[si, 0]), int(data["occ_pair"].pairs[si, 1])
            p, q = int(data["virt_pair"].pairs[di, 0]), int(data["virt_pair"].pairs[di, 1])
            for t, (ii, jj) in enumerate([(r,p),(r,q),(s,p),(s,q)]):
                k = oo_map.get((min(ii,jj), max(ii,jj)))
                if k is not None:
                    four[e, t] = oo_attr[k, 0]

        occ_feat = out["occ_pair"][src]
        virt_feat = out["virt_pair"][dst]
        pair_feat = torch.cat([
            occ_feat,
            virt_feat,
            occ_feat * virt_feat,
            torch.abs(occ_feat - virt_feat),
            ea,
            four,
        ], dim=-1)
        edge_feat = self.decoder(pair_feat)                                        # [E, hidden]

        # graph pooling
        nodes = out[self.pool_type]
        batch_n = (data[self.pool_type].batch
                   if hasattr(data[self.pool_type], "batch")
                   else torch.zeros(nodes.size(0), dtype=torch.long, device=dev))
        g_emb = global_mean_pool(nodes, batch_n).unsqueeze(0)  # [1, B, hidden]

        batch_e = (data["occ_pair"].batch[src]
                   if hasattr(data["occ_pair"], "batch")
                   else torch.zeros(E, dtype=torch.long, device=dev))

        return edge_feat, g_emb, batch_e


# ---------------------------------------------------------------------------
# Homo GNN  (ablation: single node type)
# ---------------------------------------------------------------------------

class HomoGNN(nn.Module):
    """
    Homogeneous baseline: merge all node types into one set.
    Node type is encoded as one-hot: [is_orb, is_occ_pair, is_virt_pair].
    Uses standard GATv2Conv with 3 layers.

    Output interface identical to HeteroGNN:
      (edge_features [E, hidden], graph_emb [1, 1, hidden], edge_batch [E])
    """

    def __init__(self, hidden: int = 128, heads: int = 4,
                 edge_dim: int = EDGE_DIM, pool_type: str = "orb"):
        super().__init__()
        self.hidden   = hidden
        self.heads    = heads
        self.edge_dim = edge_dim
        self.pool_type = pool_type
        h = hidden * heads

        # node-type one-hot (3 types) + raw features projected together
        self.node_proj = Linear(ORB_FEAT_DIM_BIAS, h, bias=False)
        self.type_emb  = nn.Embedding(3, h)              # type token

        # edge adapter (all edge types unified to edge_dim)
        self.ea = EdgeAttrAdapter(max(5, 1), edge_dim)   # raw max 5

        # 3-layer GATv2 (homogeneous, no HeteroConv)
        self.convs = nn.ModuleList([
            GATv2Conv(-1 if i == 0 else h, hidden, heads=heads,
                      add_self_loops=True, edge_dim=edge_dim)
            for i in range(3)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(h) for _ in range(3)])

        self.out_proj = nn.Linear(h, hidden)

        # occ_pair / virt_pair embedding (used for edge decoding)
        self.pair_proj = nn.Linear(h, hidden)

        dec_in = 4 * hidden + edge_dim + 4
        self.decoder = nn.Sequential(
            nn.LayerNorm(dec_in),
            nn.Linear(dec_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )

    # ------------------------------------------------------------------
    def _build_homo_graph(self, data: HeteroData) -> Tuple[
        torch.Tensor, torch.Tensor, Optional[torch.Tensor],
        torch.Tensor, torch.Tensor, torch.Tensor, int, int
    ]:
        """
        Merge HeteroData into a single homogeneous graph.
        Returns (x, edge_index, edge_attr, type_ids,
                 occ_offset, virt_offset, n_orb, n_occ).
        """
        dev = data["orb"].x.device

        x_orb  = data["orb"].x                             # [N_o, F_o]
        n_orb  = x_orb.size(0)
        n_occ  = data["occ_pair"].num_nodes
        n_virt = data["virt_pair"].num_nodes

        # pad feature dims to be equal (adaptive: handle 10D from env, 11D from BC)
        f_o = x_orb.size(1)
        if f_o < ORB_FEAT_DIM_BIAS:
            pad_f = ORB_FEAT_DIM_BIAS - f_o
            x_orb = torch.cat([x_orb, torch.zeros(n_orb, pad_f, device=dev)], dim=1)
            f_o = ORB_FEAT_DIM_BIAS
        elif f_o > ORB_FEAT_DIM_BIAS:
            x_orb = x_orb[:, :ORB_FEAT_DIM_BIAS]
            f_o = ORB_FEAT_DIM_BIAS

        # occ_pair and virt_pair have no raw features, use zeros
        x_occ  = torch.zeros(n_occ,  f_o, device=dev)
        x_virt = torch.zeros(n_virt, f_o, device=dev)
        x_all  = torch.cat([x_orb, x_occ, x_virt], dim=0)  # [N, F_o]

        occ_off  = n_orb
        virt_off = n_orb + n_occ

        # node type ids: 0=orb, 1=occ_pair, 2=virt_pair
        type_ids = torch.cat([
            torch.zeros(n_orb,  dtype=torch.long, device=dev),
            torch.ones (n_occ,  dtype=torch.long, device=dev),
            torch.full ((n_virt,), 2, dtype=torch.long, device=dev),
        ])

        eid = data.edge_index_dict

        def _shift(ei, src_off=0, dst_off=0):
            return torch.stack([ei[0] + src_off, ei[1] + dst_off])

        edges, attrs = [], []
        key_cv = ("occ_pair", "to",     "virt_pair")
        key_oo = ("orb",      "couple", "orb")
        key_om = ("orb",      "member", "occ_pair")
        key_vm = ("orb",      "member", "virt_pair")

        def _add(ei, ea_raw, src_off, dst_off, raw_dim):
            e = _shift(ei, src_off, dst_off)
            edges.append(e)
            if ea_raw is not None:
                a = ea_raw[:, :min(raw_dim, ea_raw.size(1))]
                if a.size(1) < self.edge_dim:
                    a = F.pad(a, (0, self.edge_dim - a.size(1)))
                attrs.append(a[:, :self.edge_dim])
            else:
                attrs.append(torch.zeros(ei.size(1), self.edge_dim, device=dev))

        ead = data.edge_attr_dict
        _add(eid[key_cv], ead.get(key_cv), occ_off,  virt_off, 5)
        _add(eid[key_oo], ead.get(key_oo), 0,         0,        1)
        _add(eid[key_om], None,             0,         occ_off,  0)
        _add(eid[key_vm], None,             0,         virt_off, 0)
        # reverse member edges
        for k in (("occ_pair","rev_member","orb"), ("virt_pair","rev_member","orb")):
            if k in eid:
                s_off = occ_off if "occ_pair" in k[0] else virt_off
                _add(eid[k], None, s_off, 0, 0)

        edge_index = torch.cat(edges,  dim=1)
        edge_attr  = torch.cat(attrs,  dim=0)   # [E_total, edge_dim]

        return (x_all, edge_index, edge_attr, type_ids,
                occ_off, virt_off, n_orb, n_occ)

    # ------------------------------------------------------------------
    def forward(self, data: HeteroData):
        (x_all, edge_index, edge_attr, type_ids,
         occ_off, virt_off, n_orb, n_occ) = self._build_homo_graph(data)

        dev = x_all.device
        h = self.hidden * self.heads

        # node features: projected raw + type embedding
        x = self.node_proj(x_all) + self.type_emb(type_ids)  # [N, h]

        # 3-layer GATv2 with residual + norm
        for conv, norm in zip(self.convs, self.norms):
            x = norm(conv(x, edge_index, edge_attr) + x).relu()
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

        x = self.out_proj(x)   # [N, hidden]

        # ── decode edge features for occ_pair -> virt_pair edges ───────────
        eid = data.edge_index_dict
        key_cv = ("occ_pair", "to",     "virt_pair")
        key_oo = ("orb",      "couple", "orb")

        src_cv, dst_cv = eid[key_cv]   # original local indices
        src_g  = src_cv + occ_off
        dst_g  = dst_cv + virt_off

        ea_cv = data.edge_attr_dict.get(key_cv)
        if ea_cv is not None:
            f = min(self.edge_dim, ea_cv.size(1))
            ea_cv_pad = F.pad(ea_cv[:, :f], (0, self.edge_dim - f))
        else:
            ea_cv_pad = torch.zeros(src_cv.size(0), self.edge_dim, device=dev)

        # four-orbital expectations
        oo_ei = eid[key_oo]
        oo_ea = data.edge_attr_dict.get(key_oo)
        oo_map = {}
        for k, (i, j) in enumerate(zip(oo_ei[0].tolist(), oo_ei[1].tolist())):
            oo_map[(min(i,j), max(i,j))] = k

        E  = src_cv.size(0)
        four = torch.zeros(E, 4, device=dev)
        occ_p_rows  = data["occ_pair"].pairs.shape[0]
        virt_p_rows = data["virt_pair"].pairs.shape[0]
        if oo_ea is not None:
            for e in range(E):
                si, di = int(src_cv[e]), int(dst_cv[e])
                if si >= occ_p_rows or di >= virt_p_rows:
                    continue
                r, s = int(data["occ_pair"].pairs[si, 0]), int(data["occ_pair"].pairs[si, 1])
                p, q = int(data["virt_pair"].pairs[di, 0]), int(data["virt_pair"].pairs[di, 1])
                for t, (ii, jj) in enumerate([(r,p),(r,q),(s,p),(s,q)]):
                    k = oo_map.get((min(ii,jj), max(ii,jj)))
                    if k is not None:
                        four[e, t] = oo_ea[k, 0]

        occ_feat = x[src_g]
        virt_feat = x[dst_g]
        pair_feat = torch.cat([
            occ_feat,
            virt_feat,
            occ_feat * virt_feat,
            torch.abs(occ_feat - virt_feat),
            ea_cv_pad,
            four,
        ], dim=-1)
        edge_feat = self.decoder(pair_feat)                                          # [E, hidden]

        # graph pooling.  For strict hetero-vs-homo ablation fairness,
        # default to pooling only the original orbital nodes, matching
        # HeteroGNN(pool_type="orb").  "all" remains available for the
        # legacy homogeneous baseline.
        if self.pool_type == "orb":
            nodes = x[:n_orb]
            batch_n = (data["orb"].batch
                       if hasattr(data["orb"], "batch")
                       else torch.zeros(n_orb, dtype=torch.long, device=dev))
        elif self.pool_type == "all":
            N = x_all.size(0)
            batch_parts = []
            for nt, count in (("orb", n_orb), ("occ_pair", n_occ), ("virt_pair", x_all.size(0) - n_orb - n_occ)):
                if hasattr(data[nt], "batch"):
                    batch_parts.append(data[nt].batch)
                else:
                    batch_parts.append(torch.zeros(count, dtype=torch.long, device=dev))
            nodes = x
            batch_n = torch.cat(batch_parts, dim=0)
        else:
            raise ValueError(f"Unsupported HomoGNN pool_type={self.pool_type!r}; expected 'orb' or 'all'")
        g_emb = global_mean_pool(nodes, batch_n).unsqueeze(0)   # [1, B, hidden]

        batch_e = (data["occ_pair"].batch[src_cv]
                   if hasattr(data["occ_pair"], "batch")
                   else torch.zeros(E, dtype=torch.long, device=dev))
        return edge_feat, g_emb, batch_e


# ---------------------------------------------------------------------------
# GNNExtractor wrapper  (same interface for both modes)
# ---------------------------------------------------------------------------

class GNNExtractor(nn.Module):
    """
    Wraps HeteroGNN or HomoGNN and returns:
      - decoded_edges_dense: [B, max_E, hidden]  (padded)
      - graph_embeddings:    [1, B, hidden]
      - edge_mask:           [B, max_E]  (True = valid)
    """
    def __init__(self, hidden: int = 128, heads: int = 4,
                 edge_dim: int = EDGE_DIM, hetero_mode: bool = True):
        super().__init__()
        self.hetero_mode = hetero_mode
        if hetero_mode:
            self.encoder = HeteroGNN(hidden, heads, edge_dim)
        else:
            self.encoder = HomoGNN(hidden, heads, edge_dim)
        self.hidden = hidden

    def forward(self, data):
        edge_flat, g_emb, edge_batch = self.encoder(data)
        edges_dense, edge_mask = to_dense_batch(edge_flat, edge_batch)
        return edges_dense, g_emb, edge_mask


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_gnn(hidden: int = 128, heads: int = 4,
              edge_dim: int = EDGE_DIM,
              hetero_mode: bool = True) -> GNNExtractor:
    return GNNExtractor(hidden, heads, edge_dim, hetero_mode)
