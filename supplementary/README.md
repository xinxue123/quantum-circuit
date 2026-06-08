# Supplementary materials

*Heterogeneous-graph operator selection for scalable and amortized quantum circuit construction*

This package is organized by the paper's narrative and the relative importance of the
experiments. Each numbered folder is one experiment block containing:
- the **generation script(s)** (how the result is produced),
- `data/` — the **actual generated data** (result JSON, logs, trained models),
- `comparison.csv` — the **key comparison** for that experiment (the headline numbers).

The reinforcement-learning agent (behavioral cloning + PPO) **proved ineffective at
scale and is omitted** from the core package (see `_omitted_rl/`); it appears only as a
complementary instantiation in the paper's Appendix.

## Layout (paper order)
| Folder | Paper artifact | Content |
|---|---|---|
| `00_data_generation/` | Methods | molecule/Hamiltonian definitions (`mol_db.py`); ADAPT-trajectory dataset (`gen_traj2.py`, 140 molecules, 1053 steps in `data/`); supervised-readout dataset (`gen_dataset.py`) |
| `01_operator_selection/` **(central)** | `tab:scaling`, `tab:adapt`, Fig. 1 | coupling/learned/gradient/random selection; scaling to (6,6)/(8,8) |
| `02_near_optimality/` | `tab:selectoropt` | learned residual (4 feature classes) + two-stage hybrid — *why no cheap selector beats coupling* |
| `03_strong_correlation/` | `tab:higherrank` | higher-rank S→T→Q on stretched H6 (UCCSDTQ) |
| `04_baselines/` | `tab:cc`, `tab:dqas` | CCSD/CCSD(T) vs FCI; DQAS-style head-to-head |
| `05_robustness/` | `tab:ccpvdz`, `tab:noise`, `tab:mapping` | cc-pVDZ basis; depolarizing+shot noise; JW/BK/parity |
| `06_scaling_20qubits/` | `fig:curve20q` | (10,10)=20-qubit budget-relaxation curves |
| `models/` | — | trained readout models (`readout_*.pt`, `residual_*.pt`) |
| `_omitted_rl/` | Appendix | note on the omitted PPO/RL component |

## Environment & how to run
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate qc_vqe
cd <repo root>            # scripts expect the repository's src/ on PYTHONPATH
export PYTHONPATH=src:src/model:scripts:${PYTHONPATH:-}
```
Each folder's script is runnable as listed in the repository `REPRODUCE.md`; the `data/`
files are the outputs of exactly those commands. FCI is the reference; chemical accuracy
= 1.6 mHa.

## Key comparisons (headline)
- **Operator selection (central):** the training-free **coupling readout reaches chemical
  accuracy 30/30 at (6,6) in 8.2±5.5 operators with zero quantum selection cost**,
  matching the gradient (ADAPT) criterion (7.6±4.9 ops) which needs 856 quantum
  evaluations/molecule; random selection fails (7/30).
- **Near-optimality:** no cheap learned residual beats coupling (held-out top-1 ≈ 0.46–0.48
  across diagonal/off-diagonal, 1-/2-body features); the two-stage hybrid yields only
  ~2–8% fewer operators. Operator count is **ansatz-limited, not selection-limited**.
- **Strong correlation:** promoting higher-rank excitations by the same criterion reaches
  **0.07 mHa (UCCSDTQ)** on stretched H6, where CCSD(T) gives 1.60 mHa.
- **Robustness:** chemical accuracy in cc-pVDZ; identical FCI/accuracy under JW/BK/parity;
  graceful noise degradation (selection itself is classical/noise-free).
- **Scaling to 20 qubits:** the coupling readout reaches chemical accuracy (C2H6 118 ops,
  C2H4 89) — budget-limited, confirming selection remains effective at 20 qubits.
