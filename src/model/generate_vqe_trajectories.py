#!/usr/bin/env python3
"""
generate_vqe_trajectories.py
============================
为26个分子生成真实的VQE轨迹数据（JSON格式）。
使用预训练的Hetero BC模型作为策略，从PPO环境收集轨迹。

Usage:
    cd /home/ucas/workspace/QC_base_graph/src/model
    CUDA_VISIBLE_DEVICES=0 python -u generate_vqe_trajectories.py --n_traj 5 --max_steps 10 --device cuda:0
"""
import os, sys, json, time, argparse, functools
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

from modules import Agent
from run_ablation_experiment import build_molecule_env, set_hetero_mode

# ========== Device handling helpers ==========

def move_hetero_graph(g, device):
    """Move all tensors in a HeteroData graph to the specified device."""
    import torch_geometric
    if not isinstance(g, torch_geometric.data.HeteroData):
        return g
    for node_type in g.node_types:
        d = vars(g[node_type])['_mapping']
        for attr, val in list(d.items()):
            if isinstance(val, torch.Tensor):
                d[attr] = val.to(device)
            elif isinstance(val, (list, tuple)):
                new_v = [x.to(device) if isinstance(x, torch.Tensor) else x for x in val]
                if any(isinstance(x, torch.Tensor) for x in val):
                    d[attr] = new_v
    for edge_type in g.edge_types:
        d = vars(g[edge_type])['_mapping']
        for attr, val in list(d.items()):
            if isinstance(val, torch.Tensor):
                d[attr] = val.to(device)
            elif isinstance(val, (list, tuple)):
                new_v = [x.to(device) if isinstance(x, torch.Tensor) else x for x in val]
                if any(isinstance(x, torch.Tensor) for x in val):
                    d[attr] = new_v
    return g


# ========== Collect one trajectory ==========

def collect_trajectory(env, agent, device, max_steps=None):
    """Run one episode, collecting gate records and final energy."""
    import torch_geometric
    
    reset_out = env.reset()
    if isinstance(reset_out, tuple):
        normal_state, obs = reset_out
    else:
        normal_state = reset_out
        obs = {}

    if max_steps is None:
        max_steps = env.max_steps

    records = []
    total_reward = 0.0
    hidden_state_data = None
    done = False
    steps = 0

    while not done and steps < max_steps:
        # Build state tensor
        state_t = torch.FloatTensor(normal_state).unsqueeze(0).unsqueeze(0).to(device)
        
        # Copy obs and move tensors to device
        qd = obs.copy()
        for k, v in qd.items():
            if isinstance(v, torch.Tensor) and not isinstance(v, torch.SymInt):
                qd[k] = v.to(device)
            elif k == 'graph' and isinstance(v, torch_geometric.data.HeteroData):
                qd[k] = move_hetero_graph(v, device)
        
        # Agent forward — same pattern as evaluate_agent in run_ablation_experiment.py
        with torch.no_grad():
            gate_out, qi_out, pred, _, h_carry, h_layer = agent(state_t, hidden_state_data, qd, None)
        
        # gate_out: dict with 'gate_logits'; qi_out: dict with 'qubit_probs'
        gate_logits = gate_out.get('gate_logits', gate_out)
        if hasattr(gate_logits, 'squeeze'):
            gate_logits = gate_logits.squeeze(0)
        qubit_probs_dict = qi_out if isinstance(qi_out, dict) else {'qubit_probs': qi_out}
        qubit_probs = qubit_probs_dict.get('qubit_probs', torch.zeros(1))
        if hasattr(qubit_probs, 'squeeze'):
            qubit_logits = qubit_probs.squeeze(0)
        else:
            qubit_logits = qubit_probs
        
        phi_mu = pred.get('mu', pred.get('predict_phi', None)) if pred else None
        hidden_state_data = h_layer

        # Sample action
        gate_idx = gate_logits.argmax(dim=-1).item()
        q_probs = torch.softmax(qubit_logits, dim=-1)
        q_indices = q_probs.argmax(dim=-1).squeeze().tolist()
        if isinstance(q_indices, int):
            q_indices = [q_indices]
        edge_idx = q_indices[0] if len(q_indices) > 0 else 0
        phi_val = phi_mu.mean().item() if phi_mu is not None and hasattr(phi_mu, 'mean') else (phi_mu.item() if phi_mu is not None and phi_mu.numel() == 1 else 0.0)
        
        # Record gate
        wires_v = obs.get('wires')
        if wires_v is None:
            wires_list = []
        elif hasattr(wires_v, 'detach'):
            wires_list = wires_v.detach().cpu().numpy().ravel().tolist()
        else:
            wires_list = list(wires_v) if hasattr(wires_v, '__iter__') else [wires_v]
        
        gate_names = ['SingleExcitation', 'DoubleExcitation', 'Population']
        gate_name = gate_names[gate_idx] if 0 <= gate_idx < len(gate_names) else f'Gate{gate_idx}'
        records.append({
            'type': gate_name,
            'gate_type': int(gate_idx),
            'wires': [int(w) for w in wires_list],
            'phi': float(phi_val),
            'energy': float(env.energy) if hasattr(env, 'energy') else 0.0
        })
        
        # Step environment
        action = (int(gate_idx), int(edge_idx), [float(phi_val)])
        normal_state, reward, done, info = env.step(action)
        total_reward += reward
        steps += 1
        
        # Update obs for next iteration
        if isinstance(info, dict):
            obs = info
        else:
            obs = {}

    return {
        'gates': records,
        'n_gates': len(records),
        'total_reward': float(total_reward),
        'final_energy': float(env.energy) if hasattr(env, 'energy') else 0.0,
        'basic_energy': float(env.basic_energy) if hasattr(env, 'basic_energy') else 0.0
    }


# ========== Main ==========

def main():
    parser = argparse.ArgumentParser(description='Generate VQE trajectories using BC agent')
    parser.add_argument('--n_traj', type=int, default=5, help='Number of trajectories per molecule')
    parser.add_argument('--max_steps', type=int, default=10, help='Max gates per trajectory')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device')
    parser.add_argument('--ckpt', type=str, default='hetero_bc_new.pt', help='BC checkpoint')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # 26 molecules
    ALL_MOLECULES = sorted([
        "H2O","C2H2","C2H4","CH2O","CH3Cl","CH3F","CH3OH","CH4","CO","CO2",
        "H2","H2CO","H2S","HCOOH","HCl","HF","LiH","N2","NH3","O3","PH3",
        "C2H2_6e","CH4_10e","H2O_10e","HF_10e","NH3_10e"
    ])
    # Skip OH (open-shell)
    SKIP = {"OH"}
    train_mols = ["H2O", "CH4", "CH2O", "H3N", "CHN", "C2H2"]

    print(f"Loading agent from {args.ckpt}...")
    agent = Agent(2, [3, 100000, 1], hidden_dim=256)
    set_hetero_mode(agent, hetero_mode=True)
    state_dict = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    agent.load_state_dict(state_dict, strict=False)
    agent = agent.to(device)
    agent.eval()
    print(f"Agent on {device}, hetero_mode={agent.hetero_mode}")

    out_base = os.path.join(os.path.dirname(__file__), '..', 'data', 'trajectories')
    os.makedirs(out_base, exist_ok=True)

    for i, mol in enumerate(ALL_MOLECULES):
        if mol in SKIP:
            print(f"=== {mol} ===  Skipped (open-shell)")
            continue
        
        mol_dir = os.path.join(out_base, mol)
        existing = len([f for f in os.listdir(mol_dir) if f.endswith('.json')]) if os.path.exists(mol_dir) else 0
        if existing >= args.n_traj:
            print(f"=== {mol} ===  Already has {existing} trajectories, skipping")
            continue
        
        print(f"\n=== {mol} ({i+1}/{len(ALL_MOLECULES)}) ===")
        try:
            env = build_molecule_env(mol)
        except Exception as e:
            print(f"  [WARN] Could not build env: {e}")
            continue
        
        n_collected = 0
        for t in range(args.n_traj):
            try:
                traj = collect_trajectory(env, agent, device, max_steps=args.max_steps)
                out_path = os.path.join(mol_dir, f'traj_{n_collected:04d}.json')
                with open(out_path, 'w') as f:
                    json.dump({'molecule': mol, **traj}, f, indent=2)
                n_collected += 1
                print(f"  [{t+1}/{args.n_traj}] {traj['n_gates']} gates, E={traj['final_energy']:.6f}")
            except Exception as e:
                print(f"  [ERROR] Trajectory {t} failed: {e}")
                import traceback
                traceback.print_exc()
        
        print(f"  Collected {n_collected}/{args.n_traj} trajectories")
    
    print("\n=== ALL DONE ===")
    print(f"Trajectories saved to: {out_base}")


if __name__ == '__main__':
    main()