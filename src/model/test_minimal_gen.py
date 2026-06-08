#!/usr/bin/env python
import sys
sys.path.insert(0, '/home/ucas/workspace/QC_base_graph/src')
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

# Fresh import with no bytecode caching
import importlib
for mod in list(sys.modules.keys()):
    if any(x in mod for x in ['behavioral', 'gym_env', 'ppo_lstm', 'utils', 'modules']):
        del sys.modules[mod]

# Import just what we need
import torch
import numpy as np
from gym_env_adapt import VQEAnsatzEnv
from ppo_lstm_model import RunningMeanStd
from pennylane import qchem
from omegaconf import DictConfig
import hydra

def generate_expert_dataset_MINIMAL(expert_trajectories_db, config):
    """Minimal version to test"""
    print("--- Generating Expert Dataset (minimal) ---")
    dataset = []
    hamiltonian_dict = {}
    
    import ase.db
    db_path = config.data.get('datapath', None)
    if db_path is None:
        raise ValueError("config.data.datapath must be set")
    db = ase.db.connect(db_path)
    db_rows = list(db.select())
    print(f"Loaded {len(db_rows)} molecules from {db_path}")
    
    train_env = VQEAnsatzEnv()
    state_dim = train_env.observation_space.shape[0]
    obs_rms = RunningMeanStd(shape=(state_dim,))
    
    for row in db_rows:
        n_atoms = row.natoms
        positions = row.positions
        atom_index = row.numbers.tolist()
        energy = float(row.data['energy_U0'][0])
        zpve = float(row.data['zpve'][0])
        symbols = row.symbols
        formula = row.formula
        hidden = {'energy_U0': energy}
        
        if formula == "CH4O" or formula == "C2H6" or formula == "H2O":
            continue
        
        if formula not in expert_trajectories_db:
            print(f"  Skipping {formula}: no trajectory")
            continue
            
        basis_set = "sto-3g"
        molecule = qchem.Molecule(symbols, positions, charge=0, mult=1, basis_name=basis_set)
        electron = min(int(molecule.n_orbitals/2.5), 6)
        if electron % 2 != 0:
            electron += 1
        orbitals = electron
        
        if hamiltonian_dict.get(formula + f"_{electron}{orbitals}") is not None:
            hamiltonian, num_qubits = hamiltonian_dict[formula + f"_{electron}{orbitals}"]
        else:
            hamiltonian, num_qubits = qchem.molecular_hamiltonian(
                symbols, positions,
                active_electrons=electron,
                active_orbitals=orbitals,
                basis=basis_set
            )
            hamiltonian_dict[formula + f"_{electron}{orbitals}"] = (hamiltonian, num_qubits)
        
        train_env.set_parameters(hamiltonian, num_qubits, hidden, electron, orbitals)
        train_env.set_symbols(formula)
        
        trajectory = expert_trajectories_db[formula]
        actions = []
        normal_state, qubit_state = train_env.reset()
        obs_rms.update(normal_state)
        
        for rec, expert_action_dict in enumerate(trajectory):
            try:
                s_norm = obs_rms.normalize(normal_state)
                gate_type_idx = train_env.gate_types.index(expert_action_dict['type'])
                qubit_indices = expert_action_dict['wires']
                qubit_index = [qubit_indices[0], qubit_indices[2], qubit_indices[1], qubit_indices[3]]
                qubit_index = train_env.find_index_by_seq(qubit_index)
                
                sorted_qubit_indices = []
                half = len(qubit_indices) // 2
                qubit_indices_a = qubit_indices[:half]
                qubit_indices_b = qubit_indices[half:]
                for a, b in zip(qubit_indices_a, qubit_indices_b):
                    sorted_qubit_indices.append(a)
                    sorted_qubit_indices.append(b)
                sorted_qubit_indices = np.array(sorted_qubit_indices)
                
                theta = np.clip(np.array([expert_action_dict['phi']]))
                
                actions.append({
                    "state": s_norm,
                    "action_gate": gate_type_idx,
                    "action_qubits": qubit_index,
                    "action_theta": theta,
                    "formula": formula  # Use local formula, not data["formula"]
                })
                
                normal_state, reward, done, qubit_state_ = train_env.step((gate_type_idx, sorted_qubit_indices, theta))
                if rec != 0 and reward <= 0.0:
                    break
                obs_rms.update(normal_state)
            except (IndexError, KeyError) as e:
                print(f"  Step {rec} failed for {formula}: {e} - skipping remaining steps")
                break
        
        dataset.append(actions)
        print(f"  {formula}: {len(actions)} steps added")
    
    print(f"--- Dataset Generated. Total samples: {len(dataset)} ---")
    return dataset, obs_rms, train_env


if __name__ == "__main__":
    from behavioral_cloning_for_graph import load_expert_trajectories
    from omegaconf import OmegaConf
    
    expert_db = load_expert_trajectories()
    config = OmegaConf.load('/home/ucas/workspace/QC_base_graph/src/model/configs/train_homo_26mol.yaml')
    
    try:
        dataset, obs_rms, train_env = generate_expert_dataset_MINIMAL(expert_db, config)
        print(f"\nSUCCESS! Dataset size: {len(dataset)}")
    except Exception as e:
        import traceback
        traceback.print_exc()