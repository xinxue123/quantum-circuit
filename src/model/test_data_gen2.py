#!/usr/bin/env python
import sys
sys.path.insert(0, '/home/ucas/workspace/QC_base_graph/src')
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

# Clear any cached modules
for mod in list(sys.modules.keys()):
    if any(x in mod for x in ['behavioral', 'gym_env', 'ppo_lstm', 'utils', 'expert']):
        del sys.modules[mod]

from behavioral_cloning_for_graph import load_expert_trajectories, generate_expert_dataset
from omegaconf import OmegaConf
import ase.db

print("Step 1: Loading trajectories...")
expert_db = load_expert_trajectories()
print(f"Loaded {len(expert_db)} trajectories")

print("\nStep 2: Loading config...")
config = OmegaConf.load('/home/ucas/workspace/QC_base_graph/src/model/configs/train_homo_26mol.yaml')
print(f"DB path: {config.data.datapath}")

print("\nStep 3: Reading DB...")
db = ase.db.connect(config.data.datapath)
db_rows = list(db.select())
print(f"DB rows: {len(db_rows)}")

print("\nStep 4: Filtering to molecules with trajectories...")
db_subset = [r for r in db_rows if r.formula in expert_db]
print(f"Filtered to {len(db_subset)} molecules with trajectories")
for r in db_subset:
    print(f"  {r.formula}: has {len(expert_db[r.formula])} traj steps")

print("\nStep 5: Trying generate_expert_dataset...")
try:
    dataset, obs_rms, train_env, _ = generate_expert_dataset(expert_db, config)
    print(f"SUCCESS! Dataset size: {len(dataset)}")
except Exception as e:
    print(f"ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()