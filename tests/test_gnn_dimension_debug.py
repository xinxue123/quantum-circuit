#!/usr/bin/env python3
"""
test_gnn_dimension_debug.py
=========================
Debug dimension issues in HeteroGNN and HomoGNN.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "model"))

import torch
from torch_geometric.data import HeteroData

from gym_env_adapt import create_static_graph_structure
from mol_db import MOL_DB, build_hamiltonian
from models.gnn import HeteroGNN, HomoGNN, ORB_FEAT_DIM, EDGE_DIM

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def main():
    print("="*70)
    print("GNN Dimension Debug")
    print("="*70)
    print(f"ORB_FEAT_DIM: {ORB_FEAT_DIM}")
    print(f"EDGE_DIM: {EDGE_DIM}")
    
    # Build H2O graph
    mol_name = "H2O"
    cfg = MOL_DB[mol_name]
    hamiltonian, num_qubits = build_hamiltonian(mol_name)
    active_electrons = cfg["ae"]
    
    print(f"\nH2O: num_qubits={num_qubits}, active_electrons={active_electrons}")
    
    data, _, _ = create_static_graph_structure(hamiltonian, active_electrons)
    
    print(f"\nGraph structure:")
    print(f"  orb nodes: {data['orb'].num_nodes}")
    print(f"  occ_pair nodes: {data['occ_pair'].num_nodes}")
    print(f"  virt_pair nodes: {data['virt_pair'].num_nodes}")
    print(f"  total nodes: {data['orb'].num_nodes + data['occ_pair'].num_nodes + data['virt_pair'].num_nodes}")
    
    print(f"\nOrb features (data['orb'].x):")
    print(f"  shape: {list(data['orb'].x.shape)}")
    print(f"  ORB_FEAT_DIM expected: {ORB_FEAT_DIM}")
    print(f"  actual feature dim: {data['orb'].x.shape[1] if data['orb'].x.numel() > 0 else 0}")
    
    print(f"\nEdge attributes:")
    ea_cv = data.edge_attr_dict.get(("occ_pair", "to", "virt_pair"), None)
    ea_oo = data.edge_attr_dict.get(("orb", "couple", "orb"), None)
    print(f"  occ->virt: {list(ea_cv.shape) if ea_cv is not None else None}")
    print(f"  orb-couple: {list(ea_oo.shape) if ea_oo is not None else None}")
    
    # Move to device
    data_dev = data.to(DEVICE)
    
    # Check dimensions at each step
    print(f"\nChecking HeteroGNN init with hidden=128, heads=4...")
    hetero_gnn = HeteroGNN(hidden=128, heads=4, edge_dim=EDGE_DIM)
    hetero_gnn = hetero_gnn.to(DEVICE)
    hetero_gnn.eval()
    
    print(f"  orb_lin weight shape: {list(hetero_gnn.orb_lin.weight.shape)}")
    print(f"  ea_occ2virt weight shape: {list(hetero_gnn.ea_occ2virt.lin.weight.shape)}")
    print(f"  ea_orb2orb weight shape: {list(hetero_gnn.ea_orb2orb.lin.weight.shape)}")
    
    print(f"\nChecking HomoGNN init with hidden=128, heads=4...")
    homo_gnn = HomoGNN(hidden=128, heads=4, edge_dim=EDGE_DIM)
    homo_gnn = homo_gnn.to(DEVICE)
    homo_gnn.eval()
    
    print(f"  node_proj weight shape: {list(homo_gnn.node_proj.weight.shape)}")
    print(f"  type_emb num_embeddings: {homo_gnn.type_emb.num_embeddings}, embedding_dim: {homo_gnn.type_emb.embedding_dim}")
    print(f"  ea weight shape: {list(homo_gnn.ea.lin.weight.shape)}")
    
    # Try forward with proper input dim
    print("\n" + "="*70)
    print("Testing HeteroGNN with correct dimensions...")
    print("="*70)
    
    # HeteroGNN: create with correct in_dim for edge adapters
    hetero_gnn_fixed = HeteroGNN(hidden=128, heads=4, edge_dim=EDGE_DIM)
    # Override edge adapters with correct input dims
    hetero_gnn_fixed.ea_occ2virt = torch.nn.Linear(1, EDGE_DIM)  # occ->virt edge_attr is [E, 1]
    hetero_gnn_fixed.ea_orb2orb = torch.nn.Linear(1, EDGE_DIM)  # orb-couple edge_attr is [E, 1]
    hetero_gnn_fixed = hetero_gnn_fixed.to(DEVICE)
    
    try:
        with torch.no_grad():
            edge_feat, g_emb, edge_batch = hetero_gnn_fixed(data_dev)
        print(f"  SUCCESS: edge_feat shape={list(edge_feat.shape)}")
        print(f"  g_emb shape={list(g_emb.shape)}")
    except Exception as e:
        print(f"  ERROR: {e}")
    
    print("\n" + "="*70)
    print("Testing HomoGNN with correct dimensions...")
    print("="*70)
    
    # HomoGNN: check what input it expects
    # HomoGNN.node_proj is Linear(ORB_FEAT_DIM, h)
    # But we need to check what the actual features look like after _build_homo_graph
    x_orb = data['orb'].x
    f_o = x_orb.size(1)
    print(f"  Orb feature dim (f_o): {f_o}")
    print(f"  HomoGNN expects Linear({ORB_FEAT_DIM}, h)")
    
    # Create HomoGNN with in_dim matching the actual input
    homo_gnn_fixed = HomoGNN(hidden=128, heads=4, edge_dim=EDGE_DIM)
    # Override node_proj with correct in_dim
    homo_gnn_fixed.node_proj = torch.nn.Linear(f_o, 128 * 4)
    homo_gnn_fixed = homo_gnn_fixed.to(DEVICE)
    
    try:
        with torch.no_grad():
            edge_feat, g_emb, edge_batch = homo_gnn_fixed(data_dev)
        print(f"  SUCCESS: edge_feat shape={list(edge_feat.shape)}")
        print(f"  g_emb shape={list(g_emb.shape)}")
    except Exception as e:
        print(f"  ERROR: {e}")
    
    print("\n" + "="*70)
    print("ROOT CAUSE ANALYSIS")
    print("="*70)
    print(f"1. ORB_FEAT_DIM=11 but actual orb feature dim={f_o}")
    print("   The graph is built with only 10 features (z_w + corr_w + 8 Laplacian PE)")
    print("   but the model expects 11 features.")
    print(f"2. HeteroGNN edge adapter expects in_dim=5 but occ->virt edge_attr has dim=1")
    print("   The edge_attr is just the coefficient sum (scalar), so dim=1, not 5.")
    print("="*70)


if __name__ == "__main__":
    main()