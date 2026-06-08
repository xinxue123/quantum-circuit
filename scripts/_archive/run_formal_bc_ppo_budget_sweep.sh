#!/usr/bin/env bash
set -euo pipefail

cd /home/ucas/workspace/QC_base_graph
source ~/miniconda3/etc/profile.d/conda.sh
conda activate qc_vqe

export PYTHONPATH=src

# Formal validation command for the non-cyclic BC -> per-molecule PPO pipeline.
# This is intentionally long-running: 4 terminal-optimizer budgets x multiple seeds.
# Use nohup/tmux or Hermes background execution.  No PPO rollouts are fed back into BC.
python src/benchmark/run_budget_sweep.py \
  --budgets 0,20,50,500 \
  --out_dir outputs/formal_bc_ppo_budget_sweep \
  -- \
  --protocols paper_small,qc26_main \
  --traj_dir src/data/trajectories_curated/curated_train \
  --seeds 0,1,2 \
  --device cuda:1 \
  --bc_epochs 20 \
  --ppo_cycles 20 \
  --eval_eps 3 \
  --max_steps 15 \
  --max_samples_per_mol 2000 \
  --ppo_train_mode heads \
  --ppo_discrete_action_strategy argmax \
  --ppo_angle_exploration_scale 0.25 \
  --ppo_reward_mode final_improvement \
  --final_opt_method_eval BFGS

python src/benchmark/summarize_budget_sweep.py \
  --root outputs/formal_bc_ppo_budget_sweep \
  --protocol paper_small

python src/benchmark/summarize_budget_sweep.py \
  --root outputs/formal_bc_ppo_budget_sweep \
  --protocol qc26_main
