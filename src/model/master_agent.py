#!/usr/bin/env python3
"""
master_agent.py
===============
Stub module. The functions master_select_action / master_select_action_random
are only called in specific PPO exploration branches inside ppo_lstm_model.py
that are NOT triggered by the current BC/eval workflows.
We provide no-op stubs so the import resolves.
"""
from typing import Tuple

def master_select_action(*args, **kwargs):
    """Stub: returns dummy actions. Only used in deprecated exploration branches."""
    # Returns (gate_type, qubit_actions, action_to_execute, log_prob, next_hidden, hidden)
    raise NotImplementedError("master_select_action is a stub - not used in current workflow")

def master_select_action_random(*args, **kwargs):
    """Stub: returns dummy random actions. Only used in deprecated exploration branches."""
    raise NotImplementedError("master_select_action_random is a stub - not used in current workflow")