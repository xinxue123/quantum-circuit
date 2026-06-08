#!/usr/bin/env python3
"""
ADAPT-VQE Trajectory Generator — 生成真实的ADAPT-VQE多步轨迹用于BC训练

核心流程：
  每个分子 → 构建分子哈密顿算子 → 生成excitation pool →
  迭代筛选最佳算子 → 收集每步的门信息/能量/梯度 →
  转换为BC训练格式

输出格式（兼容gym_env_adapt的RL环境）：
  gate: {type, wires=[q1,...], phi=float}
  energy: Hartree能量
  pool信息: 用于构建图状态

用法：
  python generate_adapt_trajectories.py --molecules H2O,CH4,LiH --n-trajs 30 --max-adapt-steps 15 --seed 42
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane import numpy as plnp
from pennylane import qchem
import torch

warnings.filterwarnings("ignore")
plnp.random.seed(42)
np.random.seed(42)

# ==============================================================================
# 分子数据库 — 覆盖全部26个分子
# ==============================================================================

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import mol_db as _mdb
# Single source of truth: derive generator schema from canonical MOL_DB
MOLECULE_DB = {k: {"symbols": v["symbols"], "geom": v["coords"], "active_e": v["ae"], "n_orbs": v["ao"]} for k, v in _mdb.MOL_DB.items()}

# ==============================================================================
# ADAPT-VQE 核心逻辑
# ==============================================================================

def get_excitation_pool(num_active_electrons, num_qubits):
    """生成excitation pool blueprints (qubit wire格式)"""
    singles_idx_pairs, doubles_idx_quads = qchem.excitations(
        electrons=num_active_electrons,
        orbitals=num_qubits
    )
    pool = []
    for w in singles_idx_pairs:
        pool.append({'type': 'SingleExcitation', 'wires': list(w)})
    for w in doubles_idx_quads:
        pool.append({'type': 'DoubleExcitation', 'wires': list(w)})
    return pool


def run_adapt_iteration(H, num_qubits, hf_state, current_gates, pool,
                        screening_steps=30, screening_lr=0.05,
                        vqe_steps=200, vqe_lr=0.05,
                        init_param=0.1):
    """
    单次ADAPT迭代：
    1. 对pool中每个算子做screening（固定已有门，优化候选门参数）
    2. 选择能量下降最多的算子
    3. 将其加入ansatz，全参数优化
    返回：(best_gate, best_param, energy_before, energy_after)
    """
    dev = qml.device('lightning.qubit', wires=num_qubits)
    
    # 当前已有门的参数（冻结）
    frozen_params = plnp.array([g['phi'] for g in current_gates], requires_grad=False)
    
    # 当前ansatz能量
    @qml.qnode(dev, interface="autograd")
    def circuit_current(params):
        qml.BasisState(hf_state, wires=range(num_qubits))
        for i, g in enumerate(current_gates):
            if g['type'] == 'SingleExcitation':
                qml.SingleExcitation(params[i], wires=g['wires'])
            else:
                qml.DoubleExcitation(params[i], wires=g['wires'])
        return qml.expval(H)
    
    E_current = circuit_current(frozen_params).item()
    
    best_gate = None
    best_param = None
    best_E_after_screening = E_current
    best_delta = -np.inf
    
    for op_idx, candidate in enumerate(pool):
        # 构造screening电路：已有门（冻结）+ 候选门（优化）
        @qml.qnode(dev, interface="autograd")
        def screening_circuit(param):
            qml.BasisState(hf_state, wires=range(num_qubits))
            # 已有的门
            for i, g in enumerate(current_gates):
                if g['type'] == 'SingleExcitation':
                    qml.SingleExcitation(frozen_params[i], wires=g['wires'])
                else:
                    qml.DoubleExcitation(frozen_params[i], wires=g['wires'])
            # 候选门
            if candidate['type'] == 'SingleExcitation':
                qml.SingleExcitation(param[0], wires=candidate['wires'])
            else:
                qml.DoubleExcitation(param[0], wires=candidate['wires'])
            return qml.expval(H)
        
        # 优化候选门参数
        opt = qml.AdamOptimizer(stepsize=screening_lr)
        param = plnp.array([init_param], requires_grad=True)
        
        E_prev = screening_circuit(param).item()
        for step in range(screening_steps):
            param, E_new = opt.step_and_cost(screening_circuit, param)
            if np.abs(E_prev - E_new) < 1e-8 and step > 5:
                break
            E_prev = E_new
        
        E_final = E_new.item() if hasattr(E_new, 'item') else float(E_new)
        delta = E_current - E_final
        
        if delta > best_delta:
            best_delta = delta
            best_gate = candidate.copy()
            best_gate['phi'] = float(param[0])
            best_param = float(param[0])
            best_E_after_screening = E_final
    
    # 如果没有找到有效算子，直接返回
    if best_gate is None:
        return None, None, None, E_current, E_current
    
    # Full-parameter optimization over the entire prefix ansatz.
    new_gates = [g.copy() for g in current_gates] + [best_gate.copy()]
    @qml.qnode(dev, interface="autograd")
    def circuit_full(params):
        qml.BasisState(hf_state, wires=range(num_qubits))
        for i, g in enumerate(new_gates):
            if g['type'] == 'SingleExcitation':
                qml.SingleExcitation(params[i], wires=g['wires'])
            else:
                qml.DoubleExcitation(params[i], wires=g['wires'])
        return qml.expval(H)
    
    all_params = plnp.array([g['phi'] for g in new_gates], requires_grad=True)
    opt_vqe = qml.AdamOptimizer(stepsize=vqe_lr)
    E_vqe = circuit_full(all_params)
    for step in range(vqe_steps):
        all_params, E_vqe = opt_vqe.step_and_cost(circuit_full, all_params)
    
    E_after = E_vqe.item() if hasattr(E_vqe, 'item') else float(E_vqe)
    
    # Update all prefix gate parameters, not only the newest gate.  Without this
    # the serialized expert circuit does not match the optimized ADAPT prefix.
    for gate, phi in zip(new_gates, all_params):
        gate['phi'] = float(phi)
    
    return new_gates, new_gates[-1], new_gates[-1]['phi'], E_current, E_after


def generate_adapt_trajectory(symbols, geom, active_e, n_orbs,
                              max_steps=15, seed=42, n_trajs=30,
                              screening_steps=20, vqe_steps=30,
                              screening_lr=0.05, vqe_lr=0.05,
                              max_pool_size=None, min_steps=0,
                              convergence_tol=1e-5):
    """
    为单个分子生成多条ADAPT-VQE轨迹
    
    每条轨迹：从HF开始，迭代添加算子直到收敛或max_steps
    每步记录：energy, selected_gate, remaining pool
    """
    rng = np.random.RandomState(seed)
    
    # 构建Hamiltonian
    H, n_qubits = _mdb.build_hamiltonian(symbols=symbols, coords=geom, ae=active_e, ao=n_orbs)
    
    hf_state = qchem.hf_state(electrons=active_e, orbitals=n_qubits)
    
    # Generate the excitation pool in spin-orbital/qubit coordinates.  The
    # previous implementation used active_e // 2, effectively generating a
    # two-electron pool for four-/six-electron active spaces and producing weak
    # or physically inconsistent experts.
    pool = get_excitation_pool(active_e, n_qubits)
    if max_pool_size is not None and int(max_pool_size) > 0 and len(pool) > int(max_pool_size):
        # For large active spaces the full excitation pool can make each ADAPT
        # iteration prohibitively slow.  Use a deterministic seed-specific
        # subset as a targeted expert-generation mode; multiple seeds cover
        # complementary pool subsets.
        idx = rng.choice(len(pool), size=int(max_pool_size), replace=False)
        pool = [pool[int(i)] for i in idx]
    if not pool:
        return [], []
    
    trajectories = []
    all_energies = []
    
    for t in range(n_trajs):
        rng_t = np.random.RandomState(seed + t * 1000 + 17)
        
        current_gates = []
        current_pool = pool.copy()
        
        traj = []
        E_prev = None
        
        for step in range(max_steps):
            # Run one ADAPT iteration.  It returns the fully reoptimized prefix
            # ansatz, so we must replace all current gates and also refresh the
            # serialized phi values from previous local steps.
            new_gates, best_gate, best_phi, E_before, E_after = run_adapt_iteration(
                H, n_qubits, hf_state, current_gates, current_pool,
                screening_steps=screening_steps, screening_lr=screening_lr,
                vqe_steps=vqe_steps, vqe_lr=vqe_lr,
                init_param=rng_t.uniform(-0.2, 0.2)
            )
            
            if best_gate is None:
                # 无有效算子，收敛
                break

            # Refresh previous trajectory records with the reoptimized prefix
            # parameters.  This keeps every serialized prefix circuit internally
            # consistent with the most recent full-ansatz VQE optimization.
            for local_idx, gate in enumerate(new_gates[:-1]):
                if local_idx < len(traj):
                    traj[local_idx]['gate']['phi'] = float(gate['phi'])
            
            # 记录这一步
            gate_record = {
                'type': best_gate['type'],
                'wires': best_gate['wires'],
                'phi': best_gate['phi'],
            }
            
            # 构建当前图状态描述（用于BC训练的图特征）
            state_desc = {
                'step': step,
                'n_gates': len(current_gates) + 1,
                'energy': E_after,
                'delta_E': E_before - E_after if E_prev is not None else 0.0,
                'gate': gate_record,
                'pool_remaining': len(current_pool),
            }
            
            traj.append(state_desc)
            all_energies.append(E_after)
            
            # 更新
            current_gates = [g.copy() for g in new_gates]
            E_prev = E_after
            
            # 移除已添加的算子
            current_pool = [p for p in current_pool 
                          if not (p['type'] == best_gate['type'] and 
                                  p['wires'] == best_gate['wires'])]
            
            # 收敛检查
            if (step + 1) >= int(min_steps) and E_before - E_after < float(convergence_tol):
                break
        
        trajectories.append(traj)
    
    return trajectories, all_energies


def convert_to_bc_format(trajectory, mol_name):
    """
    将ADAPT-VQE轨迹转换为BC训练格式
    
    RL环境期望的格式：
      gate: {type, wires=[...], phi=float}
      decision: [(wire_seq, prob, value)]
    图状态特征：n_occ_orbs, n_virt_orbs, electron_pairs, etc.
    """
    n_occ = trajectory[0].get('n_occ', 2) if trajectory else 2
    
    bc_samples = []
    for step_data in trajectory:
        gate = step_data['gate']
        wires = gate['wires']
        
        # decision格式：(wire_sequence, probability, value)
        # value是能量改善的负值（策略梯度中用作baseline）
        delta_E = step_data.get('delta_E', 0.0)
        decision = [(tuple(wires), 1.0, -delta_E)]
        
        bc_samples.append({
            'type': gate['type'],
            'phi': gate['phi'],
            'wires': wires,
            'decision': decision,
            'mol': mol_name,
            'step': step_data['step'],
            'energy': step_data['energy'],
            'delta_E': step_data.get('delta_E', 0.0),
        })
    
    return bc_samples


# ==============================================================================
# 主程序
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='ADAPT-VQE Trajectory Generator')
    parser.add_argument('--molecules', type=str, default=None,
                        help='Comma-separated list, or "all" for everything')
    parser.add_argument('--n-trajs', type=int, default=30,
                        help='Trajectories per molecule (default: 30)')
    parser.add_argument('--max-steps', type=int, default=15,
                        help='Max ADAPT iterations per trajectory (default: 15)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--output-dir', type=str,
                        default='/home/ucas/workspace/QC_base_graph/src/data/trajectories_adapt',
                        help='Output directory')
    parser.add_argument('--pool-screening-steps', type=int, default=30)
    parser.add_argument('--vqe-optimize-steps', type=int, default=50)
    parser.add_argument('--screening-lr', type=float, default=0.05)
    parser.add_argument('--vqe-lr', type=float, default=0.05)
    parser.add_argument('--max-pool-size', type=int, default=None,
                        help='Optional deterministic seed-specific subset of excitation pool for large active spaces')
    parser.add_argument('--min-steps', type=int, default=0,
                        help='Force at least this many ADAPT steps before applying convergence_tol')
    parser.add_argument('--convergence-tol', type=float, default=1e-5,
                        help='Stop after min_steps when E_before - E_after is below this threshold')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 确定要处理的分子
    if args.molecules is None or args.molecules == 'all':
        molecules = list(MOLECULE_DB.keys())
    else:
        molecules = [m.strip() for m in args.molecules.split(',')]
    
    print("=" * 70)
    print(f"ADAPT-VQE Trajectory Generator")
    print(f"  Molecules: {len(molecules)}")
    print(f"  Trajectories/molecule: {args.n_trajs}")
    print(f"  Max ADAPT steps: {args.max_steps}")
    print(f"  Seed: {args.seed}")
    print(f"  Output: {output_dir}")
    print("=" * 70)
    print()
    
    total_gates = 0
    total_trajs = 0
    
    for mol_key in molecules:
        if mol_key not in MOLECULE_DB:
            print(f"[SKIP] {mol_key}: not in database")
            sys.stdout.flush()
            continue
        
        mol_info = MOLECULE_DB[mol_key]
        n_qubits = 2 * mol_info['n_orbs']
        n_elec_spatial = mol_info['active_e'] // 2
        
        print(f"--- {mol_key} (active_e={mol_info['active_e']}, n_orbs={mol_info['n_orbs']}, {n_qubits} qubits) ---")
        sys.stdout.flush()
        
        try:
            trajectories, energies = generate_adapt_trajectory(
                mol_info['symbols'], mol_info['geom'],
                mol_info['active_e'], mol_info['n_orbs'],
                max_steps=args.max_steps,
                seed=args.seed,
                n_trajs=args.n_trajs,
                screening_steps=args.pool_screening_steps,
                vqe_steps=args.vqe_optimize_steps,
                screening_lr=args.screening_lr,
                vqe_lr=args.vqe_lr,
                max_pool_size=args.max_pool_size,
                min_steps=args.min_steps,
                convergence_tol=args.convergence_tol,
            )
            
            # 转换为BC格式并保存
            flat_samples = []
            for traj in trajectories:
                bc_samples = convert_to_bc_format(traj, mol_key)
                flat_samples.extend(bc_samples)
            
            out_path = output_dir / f"{mol_key}_adapt.json"
            with open(out_path, 'w') as f:
                json.dump(flat_samples, f, indent=2)
            
            n_gates = len(flat_samples)
            total_gates += n_gates
            total_trajs += len(trajectories)
            
            if energies:
                print(f"  {len(trajectories)} trajs, {n_gates} gates, "
                      f"energy range: [{min(energies):.4f}, {max(energies):.4f}] Ha")
            else:
                print(f"  {len(trajectories)} trajs, {n_gates} gates")
            print(f"  -> {out_path}")
            sys.stdout.flush()
            
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
    
    print()
    print(f"Done. Total: {total_trajs} trajectories, {total_gates} gates across {len(molecules)} molecules.")


if __name__ == '__main__':
    main()