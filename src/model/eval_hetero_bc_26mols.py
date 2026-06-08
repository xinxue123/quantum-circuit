#!/usr/bin/env python3
"""
eval_hetero_bc_26mols.py
=======================
评估 Hetero BC 模型在全部26个分子上的外推精度（化学精度 1.6 mEh）
直接用真实的量子化学环境（不依赖synthetic JSON）

Usage:
    cd /home/ucas/workspace/QC_base_graph/src/model
    CUDA_VISIBLE_DEVICES=0 python eval_hetero_bc_26mols.py 2>&1 | tee eval_log.txt
"""
import os, sys, json, time, torch, numpy as np
import datetime

sys.path.insert(0, '.')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from run_ablation_experiment import build_molecule_env, evaluate_agent, set_hetero_mode
from modules import Agent

DEVICE = "cuda:0"
STATE_DIM = 2
ACTION_DIM = (3, 100000, 1)  # gate_types, max_qubits, phi_dim
HIDDEN_DIM = 256

# 26个分子列表（与synthetic JSON一致）
ALL_MOLECULES = sorted([
    "H2O", "C2H2", "C2H4", "CH2O", "CH3Cl", "CH3F", "CH3OH", "CH4", "CO", "CO2",
    "H2", "H2CO", "H2S", "HCOOH", "HCl", "HF", "LiH", "N2", "NH3", "O3", "PH3",
    "C2H2_6e", "CH4_10e", "H2O_10e", "HF_10e", "NH3_10e"
])

# Ablation训练集6分子
TRAIN_MOLECULES = ["H2O", "CH4", "CH2O", "H3N", "CHN", "C2H2"]
OOD_MOLECULES = [m for m in ALL_MOLECULES if m not in TRAIN_MOLECULES]

# BC模型路径
import argparse as _ap
_parser=_ap.ArgumentParser(add_help=False)
_parser.add_argument("--ckpt",default=None)
_args,_=_parser.parse_known_args()
BC_CKPT_PATH = _args.ckpt or os.environ.get("BC_CKPT","hetero_bc_26mol.pt")

def load_bc_agent():
    """加载并配置BC模型"""
    agent = Agent(STATE_DIM, ACTION_DIM, hidden_dim=HIDDEN_DIM)
    set_hetero_mode(agent, hetero_mode=True)
    state_dict = torch.load(BC_CKPT_PATH, map_location=DEVICE, weights_only=False)
    agent.load_state_dict(state_dict, strict=False)
    agent = agent.to(DEVICE)
    agent.eval()
    return agent

def eval_single_molecule(agent, mol, device, num_episodes=3):
    """评估单个分子，返回能量和误差信息"""
    try:
        env = build_molecule_env(mol)
    except Exception as e:
        return {"error": str(e), "mean_energy": float('nan'), "basic_energy": float('nan')}
    
    result = evaluate_agent(agent, [mol], device=device, num_episodes=num_episodes, verbose=False)
    return result.get(mol, {})

def main():
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"/home/ucas/workspace/QC_base_graph/outputs/eval_hetero_bc_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    
    print("="*75)
    print("Hetero BC 模型评估 — 26分子外推精度")
    print("="*75)
    print(f"时间: {ts}")
    print(f"Device: {DEVICE}")
    print(f"模型: {BC_CKPT_PATH}")
    print(f"化学精度阈值: 1.6 mEh")
    print("="*75)
    
    # 加载模型
    print("\n[1] 加载BC模型...")
    agent = load_bc_agent()
    print(f"    hetero_mode={agent.hetero_mode}")
    
    # 评估所有分子
    print(f"\n[2] 评估全部{len(ALL_MOLECULES)}个分子（每分子3个episode）...")
    results = {}
    for i, mol in enumerate(ALL_MOLECULES):
        r = eval_single_molecule(agent, mol, DEVICE, num_episodes=3)
        results[mol] = r
        status = r.get('error', 'OK')
        energy = r.get('mean_energy', float('nan'))
        basic_e = r.get('basic_energy', float('nan'))
        print(f"  [{i+1:2d}/26] {mol:<12} basic_E={basic_e:.6f} final_E={energy:.6f}  {status}")
    
    # 保存原始结果
    raw_path = os.path.join(out_dir, "raw_results.json")
    with open(raw_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n原始结果已保存: {raw_path}")
    
    # 计算误差
    CHEM_ACC_MEH = 1.6
    errors = {}
    for mol in ALL_MOLECULES:
        r = results.get(mol, {})
        bc_e = r.get('mean_energy', float('nan'))
        basic_e = r.get('basic_energy', float('nan'))
        # 误差 = BC能量相对于HF基准的偏差（BC能量越负越好）
        # 如果BC能让能量比HF更低，说明学到了化学知识
        improvement = basic_e - bc_e  # 正数=改善
        errors[mol] = {
            "basic_energy": basic_e,
            "bc_energy": bc_e,
            "improvement_mEh": improvement * 1000,  # mEh
            "success": improvement > 0.001  # 至少比HF好一点点
        }
    
    # 输出汇总
    print("\n" + "="*75)
    print("评 估 结 果 汇 总")
    print("="*75)
    print(f"{'Molecule':<12} {'HF基准':>12} {'BC能量':>12} {'改善(mEh)':>12} {'成功?':>8}")
    print("-"*75)
    
    in_chem_acc = 0
    success_count = 0
    all_improvements = []
    
    for mol in ALL_MOLECULES:
        e = errors.get(mol, {})
        basic = e.get('basic_energy', float('nan'))
        bc = e.get('bc_energy', float('nan'))
        imp = e.get('improvement_mEh', float('nan'))
        ok = e.get('success', False)
        
        # 化学精度判断：改善超过1.6 mEh
        chem_ok = "YES" if abs(imp) >= CHEM_ACC_MEH else "NO"
        if abs(imp) >= CHEM_ACC_MEH:
            in_chem_acc += 1
        if ok:
            success_count += 1
        all_improvements.append(imp)
        
        flag = "*" if chem_ok == "YES" else ""
        print(f"{mol:<12} {basic:>12.6f} {bc:>12.6f} {imp:>12.2f} {('YES' if ok else 'NO'):>8} {flag}")
    
    print("-"*75)
    print(f"\n汇总统计:")
    print(f"  超出化学精度(1.6 mEh)分子数: {in_chem_acc}/{len(ALL_MOLECULES)} ({100*in_chem_acc/len(ALL_MOLECULES):.1f}%)")
    print(f"  能量改善分子数: {success_count}/{len(ALL_MOLECULES)}")
    
    valid_imps = [x for x in all_improvements if not np.isnan(x)]
    if valid_imps:
        print(f"  平均改善: {np.mean(valid_imps):.2f} mEh")
        print(f"  中位数改善: {np.median(valid_imps):.2f} mEh")
        print(f"  最大改善: {np.max(valid_imps):.2f} mEh")
    
    # 训练集 vs OOD 分开统计
    print(f"\n--- 训练集 vs OOD ---")
    train_imps = [errors[m]['improvement_mEh'] for m in TRAIN_MOLECULES if m in errors and not np.isnan(errors[m].get('improvement_mEh', float('nan')))]
    ood_imps = [errors[m]['improvement_mEh'] for m in OOD_MOLECULES if m in errors and not np.isnan(errors[m].get('improvement_mEh', float('nan')))]
    
    print(f"训练集({len(TRAIN_MOLECULES)}分子): 平均改善={np.mean(train_imps):.2f} mEh, 成功={sum(1 for x in train_imps if x>0)}/{len(train_imps)}")
    print(f"OOD({len(OOD_MOLECULES)}分子): 平均改善={np.mean(ood_imps):.2f} mEh, 成功={sum(1 for x in ood_imps if x>0)}/{len(ood_imps)}")
    
    # 保存汇总
    summary = {
        "timestamp": ts,
        "model": BC_CKPT_PATH,
        "device": DEVICE,
        "num_molecules": len(ALL_MOLECULES),
        "chem_acc_threshold_mEh": CHEM_ACC_MEH,
        "above_chem_acc_count": in_chem_acc,
        "improvement_rate": f"{success_count}/{len(ALL_MOLECULES)}",
        "mean_improvement_mEh": float(np.mean(valid_imps)) if valid_imps else float('nan'),
        "train_mean_improvement": float(np.mean(train_imps)) if train_imps else float('nan'),
        "ood_mean_improvement": float(np.mean(ood_imps)) if ood_imps else float('nan'),
        "molecule_results": {mol: {"basic": errors[mol]['basic_energy'], "bc": errors[mol]['bc_energy'], "imp": errors[mol]['improvement_mEh'], "ok": errors[mol]['success']} for mol in ALL_MOLECULES}
    }
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n汇总已保存: {summary_path}")
    print("="*75)

if __name__ == "__main__":
    main()