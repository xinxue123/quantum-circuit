#!/usr/bin/env python3
"""
QC_base_graph 训练启动脚本
两阶段: 1) 行为克隆(BC)预训练  2) PPO强化学习微调

用法:
  # 阶段1 - BC预训练
  python run_train.py --stage bc

  # 阶段2 - PPO微调 (在BC模型基础上)
  python run_train.py --stage ppo

  # 单步完整运行 (BC -> PPO)
  python run_train.py --stage all
"""
import os
import sys
import argparse
import subprocess

# 确保项目根目录在 Python 路径
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src/model"))

# ========== 可配置参数 ==========
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

# 路径配置
MODEL_DIR   = os.path.join(ROOT, "src/model")
DATA_DIR    = os.path.join(ROOT, "src/dbs")
CONFIG_FILE = os.path.join(MODEL_DIR, "configs/train.yaml")

# BC 预训练输出
BC_MODEL_OUT    = os.path.join(MODEL_DIR, "bc_pretrained.pt")
BC_OBS_STATS    = os.path.join(MODEL_DIR, "obs_rms_stats_bc.npz")
BC_LOSS_HISTORY = os.path.join(MODEL_DIR, "bc_loss_history.json")

# PPO 微调输出
PPO_MODEL_OUT   = os.path.join(MODEL_DIR, "ppo_finetuned.pt")
PPO_OBS_STATS   = os.path.join(MODEL_DIR, "obs_rms_stats.npz")

# 中间结果
EXPERT_JSON_DIR = MODEL_DIR  # *_4e_4o.json 等 expert trajectories


def run_bc():
    """阶段1: 行为克隆预训练"""
    print("\n" + "="*60)
    print("阶段 1/2: 行为克隆 (BC) 预训练")
    print("="*60)

    # BC 脚本会从 src/model 目录加载 expert trajectories
    # (C2H2_4e_4o.json, CH4_4e_4o.json 等)
    bc_script = os.path.join(MODEL_DIR, "behavioral_cloning_for_graph.py")

    # 修改 config 指向本地路径
    # behavioral_cloning_for_graph.py 里硬编码了 ppo_lstm_model.py 的导入
    # 需要确保它从正确路径加载
    env = os.environ.copy()
    env["PYTHONPATH"] = MODEL_DIR

    result = subprocess.run(
        [sys.executable, bc_script],
        cwd=MODEL_DIR,
        env=env,
    )
    if result.returncode != 0:
        print(f"BC 训练失败! returncode={result.returncode}")
        sys.exit(result.returncode)

    print(f"BC 预训练完成 → {BC_MODEL_OUT}")


def run_ppo():
    """阶段2: PPO 微调"""
    print("\n" + "="*60)
    print("阶段 2/2: PPO 强化学习微调")
    print("="*60)

    ppo_script = os.path.join(MODEL_DIR, "train_single_env.py")

    # 确认配置文件已指向本地路径
    # configs/train.yaml 已在之前修复
    env = os.environ.copy()
    env["PYTHONPATH"] = MODEL_DIR

    # Hydra 运行
    # 注意: train_single_env.py 使用 @hydra.main
    result = subprocess.run(
        [sys.executable, ppo_script],
        cwd=MODEL_DIR,
        env=env,
    )
    if result.returncode != 0:
        print(f"PPO 训练失败! returncode={result.returncode}")
        sys.exit(result.returncode)

    print(f"PPO 微调完成 → {PPO_MODEL_OUT}")


def check_env():
    """检查运行环境"""
    print("\n检查运行环境...")

    try:
        import torch
        print(f"  torch:       {torch.__version__} (CUDA: {torch.cuda.is_available()})")
    except ImportError as e:
        print(f"  torch:       缺失 {e}")

    try:
        import pennylane as qml
        print(f"  pennylane:   {qml.__version__}")
    except ImportError as e:
        print(f"  pennylane:   缺失 {e}")

    try:
        import pytorch_lightning
        print(f"  pytorch-lightning: {pytorch_lightning.__version__}")
    except ImportError as e:
        print(f"  pytorch-lightning: 缺失 {e}")

    try:
        import schnetpack
        print(f"  schnetpack:  {schnetpack.__version__}")
    except ImportError as e:
        print(f"  schnetpack:   缺失 {e}")

    try:
        import torch_geometric
        print(f"  torch-geometric: {torch_geometric.__version__}")
    except ImportError as e:
        print(f"  torch-geometric: 缺失 {e}")

    # 检查数据库
    db_path = os.path.join(DATA_DIR, "qm9_subset_q60_h2_t200.db")
    if os.path.exists(db_path):
        import sqlite3
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM systems")
        n = cur.fetchone()[0]
        conn.close()
        print(f"  QM9 DB:      {db_path} ({n} 分子)")
    else:
        print(f"  QM9 DB:      未找到 {db_path}")

    # 检查 expert trajectories
    expert_mols = ["C2H2", "CH4", "CH2O", "CHN", "H2O", "H3N"]
    found = []
    for mol in expert_mols:
        for suffix in ["4e_4o", "2e_2o", "6e_6o"]:
            path = os.path.join(MODEL_DIR, f"{mol}_{suffix}.json")
            if os.path.exists(path):
                found.append(f"{mol}_{suffix}")
    print(f"  Expert trajectories: {found}")

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QC_base_graph 训练")
    parser.add_argument("--stage", choices=["bc", "ppo", "all"],
                        default="all",
                        help="bc=仅行为克隆, ppo=仅PPO微调, all=完整流程")
    parser.add_argument("--check", action="store_true",
                        help="仅检查环境，不训练")
    args = parser.parse_args()

    if args.check:
        check_env()
        sys.exit(0)

    check_env()

    if args.stage in ("bc", "all"):
        run_bc()

    if args.stage in ("ppo", "all"):
        run_ppo()

    print("\n全部完成!")
