#!/usr/bin/env python3
"""
BC Training Data Converter — 将ADAPT-VQE轨迹转换为BC训练格式

BC训练期望的格式（每条样本）：
  {
    'type': 'SingleExcitation'|'DoubleExcitation',
    'phi': float,
    'wires': [q1, q2, ...],
    'decision': [(wire_seq, prob, grad), ...],
  }

wire_seq格式: [occ_a, virt_a, occ_b, virt_b] (for DoubleExcitation)
              [occ, virt] (for SingleExcitation)
"""

import json
import os
import sys
import numpy as np
from pathlib import Path

# ADAPT输出目录（来自 generate_adapt_trajectories.py）
ADAPT_DIR = Path('/home/ucas/workspace/QC_base_graph/src/data/trajectories_adapt')
# BC训练数据输出目录
OUTPUT_DIR = Path('/home/ucas/workspace/QC_base_graph/src/data/trajectories_bc')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 对应BC训练期望的分子名
MOLECULE_NAMES = {
    'H2', 'H2O', 'CH4', 'NH3', 'HF', 'LiH',
    'C2H2', 'C2H4', 'CH2O', 'CO', 'N2', 'O3', 'CO2',
    'CH3F', 'CH3Cl', 'HCl', 'CH3OH', 'H2CO', 'HCOOH',
    'H2O_10e', 'NH3_10e', 'CH4_10e', 'HF_10e',
    'CH2', 'CH3', 'CH4O', 'C2H6', 'CH3NH2', 'C2H5OH',
    'H2CO3', 'NO', 'O2', 'OH'
}


def wire_to_edge_seq(wires, gate_type):
    """
    将ADAPT-VQE的wires转换为BC期望的edge sequence格式
    
    ADAPT DoubleExcitation wires = [o1, o2, v1, v2] (occupations then virtuals)
    BC expects wire_seq = [o1, v1, o2, v2]
    
    ADAPT SingleExcitation wires = [q_occ, q_virt]
    BC expects wire_seq = [q_occ, q_virt]
    """
    if gate_type == 'DoubleExcitation':
        # [o1, o2, v1, v2] -> [o1, v1, o2, v2]
        return [wires[0], wires[2], wires[1], wires[3]]
    else:
        # SingleExcitation: [occ, virt] -> [occ, virt]
        return wires


def convert_adapt_to_bc(adapt_path, mol_name):
    """
    将单个分子的ADAPT-VQE轨迹文件转换为BC训练格式
    
    ADAPT格式：
      [{'type', 'wires', 'phi', 'mol', 'step', 'energy', 'delta_E'}, ...]
    
    BC格式：
      展平为每条样本一个gate，decision使用默认值
    """
    with open(adapt_path, 'r') as f:
        adapt_data = json.load(f)
    
    if not adapt_data:
        return []
    
    # 按轨迹分组（通过step和seed区分）
    # step 0-9 = traj 0, step 10-19 = traj 1, etc.
    # 但step重复，所以我们按step顺序来推断traj分组
    traj_samples = {}
    
    for gate in adapt_data:
        step = gate.get('step', 0)
        # 假设max_steps=12，step 0-11 = traj 0, 12-23 = traj 1
        # 但实际数据中step会重复（因为多traj），需要用energy变化来区分
        # 简单方法：按顺序每N个gate作为一个traj
        traj_id = len(traj_samples) // 12 if 'delta_E' in gate else 0
        key = (gate.get('mol', mol_name), traj_id)
        if key not in traj_samples:
            traj_samples[key] = []
        traj_samples[key].append(gate)
    
    # 转换为BC格式
    bc_samples = []
    
    for (mol, traj_id), gates in traj_samples.items():
        # 对每个gate创建BC样本
        prev_energy = None
        for g in gates:
            wire_seq = wire_to_edge_seq(g['wires'], g['type'])
            
            # decision: (wire_seq, prob, grad)
            # prob = 1.0 (uniform since all from same ADAPT run)
            # grad = -delta_E (energy improvement as reward baseline)
            delta_E = g.get('delta_E', 0.0)
            if prev_energy is not None and delta_E == 0.0:
                delta_E = prev_energy - g.get('energy', prev_energy)
            prev_energy = g.get('energy', prev_energy)
            
            decision = [(tuple(wire_seq), 1.0, -delta_E)]
            
            bc_samples.append({
                'type': g['type'],
                'phi': g['phi'],
                'wires': g['wires'],
                'decision': decision,
                'mol': mol,
                'step': g.get('step', 0),
                'energy': g.get('energy', 0.0),
                'delta_E': delta_E,
            })
    
    return bc_samples


def estimate_prob_from_pool_size(n_pool_ops, selected_idx=0):
    """
    根据pool大小估算概率
    ADAPT-VQE从pool中筛选，概率可以基于能量梯度加权
    这里使用均匀分布作为默认值
    """
    # 简单均匀分布
    if n_pool_ops > 0:
        return 1.0 / n_pool_ops
    return 1.0


def convert_with_energy_weighted_prob(adapt_path, mol_name):
    """
    转换ADAPT轨迹，使用能量梯度作为概率权重
    
    ADAPT-VQE每步选择能量下降最大的算子。
    虽然最后只选了1个，但我们可以根据筛选过程中各算子的能量梯度
    来估计其"优劣"程度，用于BC训练的监督信号。
    """
    with open(adapt_path, 'r') as f:
        adapt_data = json.load(f)
    
    if not adapt_data:
        return []
    
    # 解析数据：按step排序
    sorted_gates = sorted(adapt_data, key=lambda x: (x.get('step', 0), x.get('energy', 0)))
    
    # 估计pool大小（用于计算prob）
    # DoubleExcitation pool size ≈ n_occ_pairs * n_virt_pairs
    # 简单估计：4电子体系~6, 6电子体系~15, 10电子体系~36
    n_gates = len(sorted_gates)
    n_trajs_estimate = max(1, n_gates // 10)
    
    bc_samples = []
    for i, g in enumerate(sorted_gates):
        wire_seq = wire_to_edge_seq(g['wires'], g['type'])
        
        # prob: 基于选择顺序的逆序加权（ADAPT选择的越早通常越好）
        # delta_E越大说明这个算子越重要
        delta_E = abs(g.get('delta_E', 0.01))
        prob = delta_E / (sum(abs(x.get('delta_E', 0.01)) for x in sorted_gates) + 1e-9)
        
        decision = [(tuple(wire_seq), prob, -delta_E)]
        
        bc_samples.append({
            'type': g['type'],
            'phi': g['phi'],
            'wires': g['wires'],
            'decision': decision,
            'mol': mol_name,
            'step': g.get('step', i),
            'energy': g.get('energy', 0.0),
            'delta_E': delta_E,
        })
    
    return bc_samples


def main():
    adapt_files = list(ADAPT_DIR.glob('*_adapt.json'))
    
    print(f"Found {len(adapt_files)} ADAPT trajectory files")
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    
    total_samples = 0
    
    for adapt_path in sorted(adapt_files):
        mol_name = adapt_path.stem.replace('_adapt', '')
        
        if mol_name not in MOLECULE_NAMES:
            print(f"[SKIP] {mol_name}: not in BC molecule set")
            continue
        
        try:
            # 使用能量加权版本
            bc_samples = convert_with_energy_weighted_prob(adapt_path, mol_name)
            
            if bc_samples:
                out_path = OUTPUT_DIR / f"{mol_name}_bc.json"
                with open(out_path, 'w') as f:
                    json.dump(bc_samples, f, indent=2)
                
                print(f"{mol_name}: {len(bc_samples)} BC samples -> {out_path.name}")
                total_samples += len(bc_samples)
            else:
                print(f"[EMPTY] {mol_name}: no samples generated")
                
        except Exception as e:
            print(f"[ERROR] {mol_name}: {e}")
            import traceback
            traceback.print_exc()
    
    print()
    print(f"Total: {total_samples} BC samples from {len(adapt_files)} files")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()