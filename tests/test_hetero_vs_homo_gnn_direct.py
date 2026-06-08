#!/usr/bin/env python3
"""
test_hetero_vs_homo_gnn_direct.py
================================
Direct test of HeteroGNN vs HomoGNN forward - no Agent wrapper.

Usage:
    cd /home/ucas/workspace/QC_base_graph/src/model
    python -u ../../tests/test_hetero_vs_homo_gnn_direct.py 2>&1
"""
import os
import sys

# Setup paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "model"))

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

# Local imports
from gym_env_adapt import create_static_graph_structure, VQEAnsatzEnv
from mol_db import MOL_DB, build_hamiltonian
from models.gnn import HeteroGNN, HomoGNN, GNNExtractor, EDGE_DIM, ORB_FEAT_DIM

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def build_h2o_graph():
    """Build H2O molecule HeteroGraph for testing."""
    mol_name = "H2O"
    cfg = MOL_DB[mol_name]
    hamiltonian, num_qubits = build_hamiltonian(mol_name)
    active_electrons = cfg["ae"]
    
    data, _, _ = create_static_graph_structure(hamiltonian, active_electrons)
    return data, num_qubits, hamiltonian


def test_gnn_direct():
    """Test HeteroGNN and HomoGNN directly."""
    print("="*70)
    print("Direct HeteroGNN vs HomoGNN Test")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Hidden: 128, Heads: 4")
    print(f"EDGE_DIM: {EDGE_DIM}, ORB_FEAT_DIM: {ORB_FEAT_DIM}")
    
    # Build H2O graph
    print("\n[1] Building H2O molecule graph...")
    graph_data, num_qubits, hamiltonian = build_h2o_graph()
    print(f"    num_qubits: {num_qubits}")
    print(f"    orb nodes: {graph_data['orb'].num_nodes}")
    print(f"    occ_pair nodes: {graph_data['occ_pair'].num_nodes}")
    print(f"    virt_pair nodes: {graph_data['virt_pair'].num_nodes}")
    
    n_edges = graph_data["occ_pair", "to", "virt_pair"].edge_index.shape[1]
    print(f"    occ->virt edges: {n_edges}")
    
    # Check edge attr dimensions
    ea_cv = graph_data.edge_attr_dict.get(("occ_pair", "to", "virt_pair"), None)
    ea_oo = graph_data.edge_attr_dict.get(("orb", "couple", "orb"), None)
    print(f"    edge_attr (occ->virt) shape: {list(ea_cv.shape) if ea_cv is not None else None}")
    print(f"    edge_attr (orb-couple) shape: {list(ea_oo.shape) if ea_oo is not None else None}")
    
    # Create HeteroGNN
    print("\n[2] Creating HeteroGNN...")
    hetero_gnn = HeteroGNN(hidden=128, heads=4, edge_dim=EDGE_DIM, pool_type="orb")
    hetero_gnn = hetero_gnn.to(DEVICE)
    hetero_gnn.eval()
    
    # Create HomoGNN
    print("[3] Creating HomoGNN...")
    homo_gnn = HomoGNN(hidden=128, heads=4, edge_dim=EDGE_DIM)
    homo_gnn = homo_gnn.to(DEVICE)
    homo_gnn.eval()
    
    # Move graph to device
    graph_data_device = graph_data.to(DEVICE)
    
    # Run HeteroGNN
    print("\n[4] Running HeteroGNN forward...")
    try:
        with torch.no_grad():
            edge_feat_h, g_emb_h, edge_batch_h = hetero_gnn(graph_data_device)
        print(f"    edge_feat shape: {list(edge_feat_h.shape)}")
        print(f"    g_emb shape: {list(g_emb_h.shape)}")
        print(f"    edge_batch shape: {list(edge_batch_h.shape)}")
        print(f"    edge_feat norm: {edge_feat_h.norm().item():.6f}")
        print(f"    g_emb norm: {g_emb_h.norm().item():.6f}")
        hetero_success = True
    except Exception as e:
        print(f"    ERROR: {e}")
        hetero_success = False
    
    # Run HomoGNN
    print("\n[5] Running HomoGNN forward...")
    try:
        with torch.no_grad():
            edge_feat_ho, g_emb_ho, edge_batch_ho = homo_gnn(graph_data_device)
        print(f"    edge_feat shape: {list(edge_feat_ho.shape)}")
        print(f"    g_emb shape: {list(g_emb_ho.shape)}")
        print(f"    edge_batch shape: {list(edge_batch_ho.shape)}")
        print(f"    edge_feat norm: {edge_feat_ho.norm().item():.6f}")
        print(f"    g_emb norm: {g_emb_ho.norm().item():.6f}")
        homo_success = True
    except Exception as e:
        print(f"    ERROR: {e}")
        homo_success = False
    
    # Compare
    if hetero_success and homo_success:
        print("\n[6] Comparing outputs...")
        diff_edge = (edge_feat_h - edge_feat_ho).abs()
        diff_emb = (g_emb_h - g_emb_ho).abs()
        
        print(f"    edge_feat max_diff: {diff_edge.max().item():.6f}")
        print(f"    edge_feat mean_diff: {diff_edge.mean().item():.6f}")
        print(f"    g_emb max_diff: {diff_emb.max().item():.6f}")
        print(f"    g_emb mean_diff: {diff_emb.mean().item():.6f}")
        
        # Norm comparison
        print(f"\n    Hetero edge_norm: {edge_feat_h.norm().item():.6f}")
        print(f"    Homo edge_norm: {edge_feat_ho.norm().item():.6f}")
        print(f"    Hetero emb_norm: {g_emb_h.norm().item():.6f}")
        print(f"    Homo emb_norm: {g_emb_ho.norm().item():.6f}")
        
        # Check for NaN/Inf
        print(f"\n    Hetero has_nan: {torch.isnan(edge_feat_h).any().item()}")
        print(f"    Homo has_nan: {torch.isnan(edge_feat_ho).any().item()}")
        print(f"    Hetero has_inf: {torch.isinf(edge_feat_h).any().item()}")
        print(f"    Homo has_inf: {torch.isinf(edge_feat_ho).any().item()}")
        
        # Summary
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        if diff_edge.max().item() < 1e-3:
            print("  Status: PASS - outputs very similar")
        elif diff_edge.max().item() < 0.1:
            print("  Status: WARN - small differences")
        else:
            print("  Status: FAIL - large differences")
    else:
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"  HeteroGNN: {'OK' if hetero_success else 'FAILED'}")
        print(f"  HomoGNN: {'OK' if homo_success else 'FAILED'}")
    
    print("="*70)
    
    return hetero_success, homo_success


if __name__ == "__main__":
    test_gnn_direct()