#!/usr/bin/env python3
"""
test_hetero_vs_homo_gnn.py
==========================
Compare HeteroGNN vs HomoGNN forward outputs on real H2O molecule.

This test:
1. Loads H2O molecule graph from benchmark data
2. Runs HeteroGNN forward with properly dimensioned inputs
3. Runs HomoGNN forward with properly dimensioned inputs
4. Compares outputs to see if they differ significantly

Usage:
    cd /home/ucas/workspace/QC_base_graph/src/model
    python -u ../../tests/test_hetero_vs_homo_gnn.py 2>&1
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "model"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from gym_env_adapt import create_static_graph_structure, VQEAnsatzEnv
from mol_db import MOL_DB, build_hamiltonian
from models.gnn import HeteroGNN, HomoGNN, GNNExtractor, EDGE_DIM

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
HIDDEN = 128
HEADS = 4
EDGE_DIM = 5


def build_h2o_graph():
    """Build H2O molecule HeteroGraph."""
    mol_name = "H2O"
    cfg = MOL_DB[mol_name]
    hamiltonian, num_qubits = build_hamiltonian(mol_name)
    active_electrons = cfg["ae"]
    
    data, _, _ = create_static_graph_structure(hamiltonian, active_electrons)
    return data.to(DEVICE), num_qubits


def patch_edge_attr_adapter(model, key, correct_in_dim):
    """Patch an edge attribute adapter to use the correct input dimension."""
    old_lin = model.edge_adapters[key] if hasattr(model, 'edge_adapters') else None
    if old_lin is not None:
        new_lin = nn.Linear(correct_in_dim, EDGE_DIM)
        new_lin.weight.data = old_lin.weight.data[:EDGE_DIM, :correct_in_dim] if old_lin.weight.shape[1] >= correct_in_dim else old_lin.weight.data
        new_lin.bias.data = old_lin.bias.data[:EDGE_DIM]
        if hasattr(model, 'edge_adapters'):
            model.edge_adapters[key] = new_lin
    return model


def create_patched_hetero_gnn():
    """Create HeteroGNN with properly dimensioned components."""
    model = HeteroGNN(hidden=HIDDEN, heads=HEADS, edge_dim=EDGE_DIM)
    
    # The graph has 10 orb features, not 11
    f_o = 10  # actual feature dim from graph
    model.orb_lin = nn.Linear(f_o, HIDDEN * HEADS)
    
    # The occ->virt edge has 1 feature (coeff sum), not 5
    model.ea_occ2virt = nn.Linear(1, EDGE_DIM)
    # The orb-couple edge has 1 feature, not 1 (but we need to verify)
    # Actually orb-couple also has dim=1, so ea_orb2orb is correct
    
    model = model.to(DEVICE)
    return model


def create_patched_homo_gnn():
    """Create HomoGNN with properly dimensioned components."""
    model = HomoGNN(hidden=HIDDEN, heads=HEADS, edge_dim=EDGE_DIM)
    
    # The graph has 10 orb features, not 11
    f_o = 10  # actual feature dim from graph
    model.node_proj = nn.Linear(f_o, HIDDEN * HEADS)
    
    # HomoGNN uses a single EdgeAttrAdapter for all edge types
    # Its ea expects max(5, 1) = 5 input dim but we have 1
    # However, HomoGNN's _build_homo_graph pads to EDGE_DIM before passing to ea
    # So we need to check that it handles correctly
    
    model = model.to(DEVICE)
    return model


def compare_gnn_outputs():
    """Run comparison of HeteroGNN vs HomoGNN."""
    print("="*70)
    print("HeteroGNN vs HomoGNN Forward Comparison (H2O molecule)")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Hidden: {HIDDEN}, Heads: {HEADS}, Edge_dim: {EDGE_DIM}")
    
    # Build H2O graph
    print("\n[1] Building H2O graph...")
    graph, num_qubits = build_h2o_graph()
    print(f"    num_qubits: {num_qubits}")
    print(f"    orb nodes: {graph['orb'].num_nodes}")
    print(f"    occ_pair nodes: {graph['occ_pair'].num_nodes}")
    print(f"    virt_pair nodes: {graph['virt_pair'].num_nodes}")
    print(f"    occ->virt edges: {graph['occ_pair', 'to', 'virt_pair'].edge_index.shape[1]}")
    print(f"    orb x shape: {list(graph['orb'].x.shape)}")
    print(f"    occ->virt edge_attr shape: {list(graph.edge_attr_dict[('occ_pair', 'to', 'virt_pair')].shape)}")
    print(f"    orb-couple edge_attr shape: {list(graph.edge_attr_dict[('orb', 'couple', 'orb')].shape)}")
    
    # Create patched models
    print("\n[2] Creating patched HeteroGNN...")
    hetero_gnn = create_patched_hetero_gnn()
    hetero_gnn.eval()
    print(f"    orb_lin: {list(hetero_gnn.orb_lin.weight.shape)}")
    print(f"    ea_occ2virt: {list(hetero_gnn.ea_occ2virt.weight.shape)}")
    
    print("\n[3] Creating patched HomoGNN...")
    homo_gnn = create_patched_homo_gnn()
    homo_gnn.eval()
    print(f"    node_proj: {list(homo_gnn.node_proj.weight.shape)}")
    
    # Run HeteroGNN
    print("\n[4] Running HeteroGNN forward...")
    try:
        with torch.no_grad():
            edge_feat_h, g_emb_h, edge_batch_h = hetero_gnn(graph)
        print(f"    edge_feat: shape={list(edge_feat_h.shape)}, norm={edge_feat_h.norm().item():.4f}")
        print(f"    g_emb: shape={list(g_emb_h.shape)}, norm={g_emb_h.norm().item():.4f}")
        hetero_ok = True
    except Exception as e:
        print(f"    ERROR: {e}")
        hetero_ok = False
        edge_feat_h, g_emb_h = None, None
    
    # Run HomoGNN
    print("\n[5] Running HomoGNN forward...")
    try:
        with torch.no_grad():
            edge_feat_ho, g_emb_ho, edge_batch_ho = homo_gnn(graph)
        print(f"    edge_feat: shape={list(edge_feat_ho.shape)}, norm={edge_feat_ho.norm().item():.4f}")
        print(f"    g_emb: shape={list(g_emb_ho.shape)}, norm={g_emb_ho.norm().item():.4f}")
        homo_ok = True
    except Exception as e:
        print(f"    ERROR: {e}")
        homo_ok = False
        edge_feat_ho, g_emb_ho = None, None
    
    # Compare outputs
    print("\n[6] Comparing outputs...")
    if hetero_ok and homo_ok:
        diff_edge = (edge_feat_h - edge_feat_ho).abs()
        diff_emb = (g_emb_h - g_emb_ho).abs()
        
        print(f"    edge_feat max_diff: {diff_edge.max().item():.6f}")
        print(f"    edge_feat mean_diff: {diff_edge.mean().item():.6f}")
        print(f"    g_emb max_diff: {diff_emb.max().item():.6f}")
        print(f"    g_emb mean_diff: {diff_emb.mean().item():.6f}")
        
        # Shape comparison
        print(f"\n    hetero edge_feat shape: {list(edge_feat_h.shape)}")
        print(f"    homo edge_feat shape: {list(edge_feat_ho.shape)}")
        print(f"    hetero g_emb shape: {list(g_emb_h.shape)}")
        print(f"    homo g_emb shape: {list(g_emb_ho.shape)}")
        
        # Norm comparison
        print(f"\n    hetero edge_feat norm: {edge_feat_h.norm().item():.6f}")
        print(f"    homo edge_feat norm: {edge_feat_ho.norm().item():.6f}")
        print(f"    hetero g_emb norm: {g_emb_h.norm().item():.6f}")
        print(f"    homo g_emb norm: {g_emb_ho.norm().item():.6f}")
        
        # Relative difference
        rel_diff_edge = diff_edge.mean().item() / (edge_feat_h.norm().item() + 1e-8)
        rel_diff_emb = diff_emb.mean().item() / (g_emb_h.norm().item() + 1e-8)
        print(f"\n    relative edge_diff: {rel_diff_edge:.4%}")
        print(f"    relative emb_diff: {rel_diff_emb:.4%}")
        
        # Summary judgment
        print("\n" + "="*70)
        print("VERDICT")
        print("="*70)
        if diff_edge.max().item() < 1e-3 and diff_emb.max().item() < 1e-3:
            print("  OUTPUTS ARE ESSENTIALLY IDENTICAL (max_diff < 1e-3)")
            print("  Hetero and Homo GNN produce the same results.")
        elif diff_edge.max().item() < 0.1:
            print("  SMALL DIFFERENCES DETECTED (1e-3 <= max_diff < 0.1)")
            print("  Hetero and Homo GNN produce similar but not identical results.")
            print("  This is EXPECTED because they use different architectures.")
        else:
            print("  LARGE DIFFERENCES DETECTED (max_diff >= 0.1)")
            print("  Hetero and Homo GNN produce significantly different results.")
        
        # Check for NaN
        print(f"\n  hetero has_nan: {torch.isnan(edge_feat_h).any().item()}")
        print(f"  homo has_nan: {torch.isnan(edge_feat_ho).any().item()}")
        print(f"  hetero has_inf: {torch.isinf(edge_feat_h).any().item()}")
        print(f"  homo has_inf: {torch.isinf(edge_feat_ho).any().item()}")
    else:
        print("\n" + "="*70)
        print("VERDICT")
        print("="*70)
        print(f"  HeteroGNN: {'OK' if hetero_ok else 'FAILED'}")
        print(f"  HomoGNN: {'OK' if homo_ok else 'FAILED'}")
    
    print("="*70)
    return hetero_ok, homo_ok


if __name__ == "__main__":
    compare_gnn_outputs()