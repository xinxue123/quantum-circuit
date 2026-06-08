# Omitted: PPO / reinforcement-learning agent

The reinforcement-learning instantiation (behavioral cloning + PPO) does not scale to larger active spaces as well as the training-free graph readout, and is therefore **omitted from this supplementary package**. It appears only as a complementary instantiation in the paper's Appendix. Its training code (`run_ablation.py`, `train_bc.py`, `train_ppo.py`) and per-seed checkpoints remain in the main repository for completeness but are not part of the core, effective methodology demonstrated here.
