#!/usr/bin/env python
import sys
sys.path.insert(0, '/home/ucas/workspace/QC_base_graph/src')

from omegaconf import OmegaConf
from behavioral_cloning_for_graph import load_expert_trajectories, generate_expert_dataset

# Load trajectories
expert_db = load_expert_trajectories()
print(f'\nTrajectories loaded: {len(expert_db)}')

# Load config
config = OmegaConf.load('/home/ucas/workspace/QC_base_graph/src/model/configs/train_homo_26mol.yaml')
print(f'Config loaded. data.datapath={config.data.datapath}')

# Check overlap
import ase.db
db = ase.db.connect(config.data.datapath)
db_rows = list(db.select())
db_formulas = {r.formula for r in db_rows}
traj_formulas = set(expert_db.keys())
overlap = db_formulas & traj_formulas
print(f'\nDB molecules: {sorted(db_formulas)}')
print(f'Overlap with trajectories: {sorted(overlap)}')
print(f'DB only (no traj): {sorted(db_formulas - traj_formulas)}')

# Try generating dataset
print('\n--- Trying generate_expert_dataset ---')
try:
    dataset, obs_rms, train_env, _ = generate_expert_dataset(expert_db, config)
    print(f'SUCCESS! Dataset size: {len(dataset)}')
except Exception as e:
    print(f'ERROR: {type(e).__name__}: {e}')
    import traceback
    traceback.print_exc()