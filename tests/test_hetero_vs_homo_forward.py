#!/usr/bin/env python3
"""
test_hetero_vs_homo_forward.py
================================
Diagnose hetero vs homo Agent GNN forward differences.

Loads a real H2O molecule graph, runs both hetero and homo Agent forward,
and compares the outputs.

Usage:
    cd /home/ucas/workspace/QC_base_graph/src/model
    python -u ../../tests/test_hetero_vs_homo_forward.py 2>&1 | tee hetero_homo_diag.txt
"""
import os
import sys

# Setup paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "model"))

import torch
import numpy as np
from torch_geometric.data import HeteroData

# Local imports
from gym_env_adapt import create_static_graph_structure, VQEAnsatzEnv
from mol_db import MOL_DB, build_hamiltonian
from modules import Agent
from run_ablation_experiment import set_hetero_mode, build_molecule_env

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
STATE_DIM = 2
ACTION_DIM = (3, 100000, 1)  # gate_types, max_qubits, phi_dim
HIDDEN_DIM = 256


def build_h2o_graph():
    """Build H2O molecule HeteroGraph for testing."""
    mol_name = "H2O"
    cfg = MOL_DB[mol_name]
    hamiltonian, num_qubits = build_hamiltonian(mol_name)
    active_electrons = cfg["ae"]
    
    data, _, _ = create_static_graph_structure(hamiltonian, active_electrons)
    return data, num_qubits, hamiltonian


def make_qubit_state_dict(graph_data, num_qubits):
    """Create a minimal qubit_state_dict for Agent forward."""
    n_edges = graph_data["occ_pair", "to", "virt_pair"].edge_index.shape[1]
    
    qubit_state_dict = {
        "gate_type": torch.tensor([[1]]),  # 1 = DoubleExcitation
        "wires": torch.tensor([[0.0]]),       # wire index as float
        "phi": torch.tensor([[[0.01, 0.02]]]),      # phi needs 2D input [seq, batch, 2]
        "graph": graph_data,
        "gradient_list": torch.randn(1, 1, 12),  # dummy gradient
    }
    return qubit_state_dict, n_edges


def run_agent_forward(agent, hetero_mode, graph_data, num_qubits, device):
    """Run agent forward and return key outputs."""
    agent.eval()
    set_hetero_mode(agent, hetero_mode)
    agent = agent.to(device)
    
    qubit_state_dict, n_edges = make_qubit_state_dict(graph_data, num_qubits)
    
    # Move all tensors in qubit_state_dict to device
    for k, v in qubit_state_dict.items():
        if hasattr(v, 'to'):
            qubit_state_dict[k] = v.to(device)
    
    # Build normal_state: [1, 1, STATE_DIM]
    normal_state = torch.randn(1, 1, STATE_DIM).to(device)
    
    with torch.no_grad():
        gate_out, qi_out, pred, _, h_carry, h_layer = agent(
            normal_state, None, qubit_state_dict, None
        )
    
    return {
        "gate_logits": gate_out.get("gate_logits") if isinstance(gate_out, dict) else gate_out,
        "qubit_probs": qi_out.get("qubit_probs") if isinstance(qi_out, dict) else qi_out,
        "pred": pred,
        "n_edges": n_edges,
    }


def compare_outputs(hetero_out, homo_out, verbose=True):
    """Compare hetero and homo outputs."""
    diffs = {}
    
    for key in hetero_out:
        if key == "n_edges":
            diffs[key] = f"same={hetero_out[key] == homo_out[key]}, hetero={hetero_out[key]}, homo={homo_out[key]}"
            continue
            
        h_tensor = hetero_out[key]
        ho_tensor = homo_out[key]
        
        if h_tensor is None or ho_tensor is None:
            diffs[key] = f"None: hetero={h_tensor is not None}, homo={ho_tensor is not None}"
            continue
            
        if isinstance(h_tensor, torch.Tensor):
            diff = (h_tensor - ho_tensor).abs()
            diffs[key] = {
                "max_diff": diff.max().item(),
                "mean_diff": diff.mean().item(),
                "hetero_norm": h_tensor.norm().item(),
                "homo_norm": ho_tensor.norm().item(),
                "hetero_shape": list(h_tensor.shape),
                "homo_shape": list(ho_tensor.shape),
            }
        else:
            diffs[key] = f"non-tensor: {type(h_tensor)}"
    
    if verbose:
        print("\n" + "="*70)
        print("COMPARISON: Hetero vs Homo Agent Forward")
        print("="*70)
        for k, v in diffs.items():
            if isinstance(v, dict) and "max_diff" in v:
                print(f"  {k}:")
                print(f"    hetero_shape={v['hetero_shape']}, homo_shape={v['homo_shape']}")
                print(f"    hetero_norm={v['hetero_norm']:.6f}, homo_norm={v['homo_norm']:.6f}")
                print(f"    max_diff={v['max_diff']:.6f}, mean_diff={v['mean_diff']:.6f}")
            else:
                print(f"  {k}: {v}")
        print("="*70)
    
    return diffs


def check_gnn_encoder_details(agent_hetero, agent_homo, graph_data, device):
    """Check the GNN encoder output in detail."""
    print("\n" + "="*70)
    print("GNN Encoder Detailed Analysis")
    print("="*70)
    
    for name, agent, hetero_mode in [("Hetero", agent_hetero, True), ("Homo", agent_homo, False)]:
        agent.eval()
        set_hetero_mode(agent, hetero_mode)
        agent = agent.to(device)
        
        # Get the graph encoder
        gnn_enc = agent.current_graph_encoder
        gnn_enc.eval()
        
        with torch.no_grad():
            edge_feat, graph_emb, edge_batch = gnn_enc(graph_data)
        
        print(f"\n{name} GNN Output:")
        print(f"  edge_feat shape: {list(edge_feat.shape)}")
        print(f"  graph_emb shape: {list(graph_emb.shape)}")
        print(f"  edge_batch shape: {list(edge_batch.shape)}")
        print(f"  edge_feat norm: {edge_feat.norm().item():.6f}")
        print(f"  graph_emb norm: {graph_emb.norm().item():.6f}")
        print(f"  edge_feat mean: {edge_feat.mean().item():.6f}")
        print(f"  edge_feat std: {edge_feat.std().item():.6f}")
        
        # Check for NaN
        has_nan = torch.isnan(edge_feat).any().item()
        has_inf = torch.isinf(edge_feat).any().item()
        print(f"  has_nan: {has_nan}, has_inf: {has_inf}")
        
    print("="*70)


def main():
    print("="*70)
    print("Hetero vs Homo Agent GNN Forward Diagnosis")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Hidden dim: {HIDDEN_DIM}")
    print(f"State dim: {STATE_DIM}")
    
    # Build H2O graph
    print("\n[1] Building H2O molecule graph...")
    graph_data, num_qubits, hamiltonian = build_h2o_graph()
    print(f"    num_qubits: {num_qubits}")
    print(f"    orb nodes: {graph_data['orb'].num_nodes}")
    print(f"    occ_pair nodes: {graph_data['occ_pair'].num_nodes}")
    print(f"    virt_pair nodes: {graph_data['virt_pair'].num_nodes}")
    
    n_edges = graph_data["occ_pair", "to", "virt_pair"].edge_index.shape[1]
    print(f"    occ->virt edges: {n_edges}")
    
    # Create agents
    print("\n[2] Creating Hetero and Homo agents...")
    agent_hetero = Agent(STATE_DIM, ACTION_DIM, hidden_dim=HIDDEN_DIM, hetero_mode=True)
    agent_homo = Agent(STATE_DIM, ACTION_DIM, hidden_dim=HIDDEN_DIM, hetero_mode=False)
    
    print(f"    hetero_agent hetero_mode: {agent_hetero.hetero_mode}")
    print(f"    homo_agent hetero_mode: {agent_homo.hetero_mode}")
    
    # Run forward pass for each
    print("\n[3] Running forward passes...")
    
    print("\n  [Hetero Agent]")
    hetero_out = run_agent_forward(agent_hetero, True, graph_data, num_qubits, DEVICE)
    for k, v in hetero_out.items():
        if k != "n_edges" and isinstance(v, torch.Tensor):
            print(f"    {k}: shape={list(v.shape)}, norm={v.norm().item():.6f}")
    
    print("\n  [Homo Agent]")
    homo_out = run_agent_forward(agent_homo, False, graph_data, num_qubits, DEVICE)
    for k, v in homo_out.items():
        if k != "n_edges" and isinstance(v, torch.Tensor):
            print(f"    {k}: shape={list(v.shape)}, norm={v.norm().item():.6f}")
    
    # Compare outputs
    print("\n[4] Comparing outputs...")
    diffs = compare_outputs(hetero_out, homo_out)
    
    # Check GNN encoder details
    print("\n[5] GNN Encoder detailed analysis...")
    check_gnn_encoder_details(agent_hetero, agent_homo, graph_data, DEVICE)
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    # Find the largest differences
    max_diff_key = None
    max_diff_val = 0
    for k, v in diffs.items():
        if isinstance(v, dict) and "max_diff" in v:
            if v["max_diff"] > max_diff_val:
                max_diff_val = v["max_diff"]
                max_diff_key = k
    
    print(f"  Largest difference: {max_diff_key} (max_diff={max_diff_val:.6f})")
    
    if max_diff_val < 1e-3:
        print("  Status: PASS - outputs are very similar (max_diff < 1e-3)")
    elif max_diff_val < 0.1:
        print("  Status: WARN - small differences detected (1e-3 <= max_diff < 0.1)")
    else:
        print("  Status: FAIL - large differences detected (max_diff >= 0.1)")
    
    print("="*70)
    
    return diffs


if __name__ == "__main__":
    main()