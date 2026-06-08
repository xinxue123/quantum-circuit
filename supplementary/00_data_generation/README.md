# Data generation

`mol_db.py` defines molecules/active-space Hamiltonians (STO-3G/cc-pVDZ, Jordan-Wigner). `gen_traj2.py` runs ADAPT-VQE to produce the operator-selection trajectory dataset (`data/traj_66_full.json` + `traj_88_*.json`: 140 molecules, 1053 steps, each = pool features + ADAPT's chosen operators + amplitudes), used to train/evaluate the supervised and residual readouts. `gen_dataset.py` produces per-operator (features, one-shot |gradient|) labels for the supervised readout.
