import sys
import unittest
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.ppo_trainer import configure_actor_trainability


class DummyActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.paiNN = nn.Linear(4, 4)
        self.priori_embed = nn.LSTM(4, 4)
        self.normal_state_encoder = nn.Linear(2, 4)
        self.current_graph_encoder = nn.Linear(4, 4)
        self.history_encoder = nn.LSTM(4, 4)
        self.history_down = nn.Linear(4, 4)
        self.angle_head = nn.Linear(4, 1)
        self.gate_head = nn.Linear(4, 2)
        self.qubit_proj = nn.Linear(4, 1)
        self.trans_bias = nn.Linear(4, 4)
        self.edge_state_scorer = nn.Linear(4, 1)
        self.qubit_info_norm = nn.LayerNorm(4)
        self.normal_info_norm = nn.LayerNorm(4)


class PPOActorFreezingTest(unittest.TestCase):
    def test_angle_only_mode_freezes_backbone_and_discrete_heads(self):
        actor = DummyActor()

        trainable = configure_actor_trainability(actor, freeze_backbone=True, train_mode="angle_only")

        self.assertFalse(actor.paiNN.weight.requires_grad)
        self.assertFalse(actor.priori_embed.weight_ih_l0.requires_grad)
        self.assertFalse(actor.normal_state_encoder.weight.requires_grad)
        self.assertFalse(actor.current_graph_encoder.weight.requires_grad)
        self.assertFalse(actor.history_down.weight.requires_grad)

        self.assertTrue(actor.angle_head.weight.requires_grad)
        self.assertFalse(actor.gate_head.weight.requires_grad)
        self.assertFalse(actor.qubit_proj.weight.requires_grad)
        self.assertFalse(actor.trans_bias.weight.requires_grad)
        self.assertFalse(actor.edge_state_scorer.weight.requires_grad)

        self.assertIn("angle_head.weight", trainable)
        self.assertNotIn("gate_head.weight", trainable)
        self.assertNotIn("paiNN.weight", trainable)
        self.assertNotIn("current_graph_encoder.weight", trainable)

    def test_heads_mode_keeps_discrete_and_angle_heads_trainable(self):
        actor = DummyActor()

        trainable = configure_actor_trainability(actor, freeze_backbone=True, train_mode="heads")

        self.assertFalse(actor.paiNN.weight.requires_grad)
        self.assertFalse(actor.current_graph_encoder.weight.requires_grad)
        self.assertTrue(actor.angle_head.weight.requires_grad)
        self.assertTrue(actor.gate_head.weight.requires_grad)
        self.assertTrue(actor.qubit_proj.weight.requires_grad)
        self.assertTrue(actor.trans_bias.weight.requires_grad)
        self.assertTrue(actor.edge_state_scorer.weight.requires_grad)
        self.assertIn("angle_head.weight", trainable)
        self.assertIn("gate_head.weight", trainable)
        self.assertIn("qubit_proj.weight", trainable)

    def test_train_all_params_leaves_backbone_trainable(self):
        actor = DummyActor()

        trainable = configure_actor_trainability(actor, freeze_backbone=False)

        self.assertTrue(actor.paiNN.weight.requires_grad)
        self.assertTrue(actor.current_graph_encoder.weight.requires_grad)
        self.assertTrue(actor.angle_head.weight.requires_grad)
        self.assertTrue(actor.gate_head.weight.requires_grad)
        self.assertIn("paiNN.weight", trainable)
        self.assertIn("gate_head.weight", trainable)

    def test_rollout_uses_trainer_max_steps_for_online_state_features(self):
        import numpy as np
        import torch
        from training.ppo_trainer import PPOTrainer
        from training.state_features import TOTAL_STATE_DIM

        class TinyEnv:
            max_steps = 99
            basic_energy = 0.0
            energy = 0.0
            obs = {}

            def __init__(self):
                self.step_count = 0

            def reset(self):
                self.step_count = 0
                return np.zeros(2, dtype=np.float32)

            def step(self, action):
                self.step_count += 1
                done = self.step_count >= 2
                return np.array([0.1, 0.0], dtype=np.float32), 0.1, done, {}

        class TinyAgent(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(1))

            def forward(self, state_t, hidden=None, qstate=None):
                B = state_t.shape[1]
                gate_logits = torch.zeros(1, B, 2, device=state_t.device)
                q_logits = torch.zeros(1, B, 3, device=state_t.device)
                mu = torch.zeros(1, B, 1, device=state_t.device)
                log_sigma = torch.zeros(1, B, 1, device=state_t.device)
                value = torch.zeros(1, B, 1, device=state_t.device)
                return {"gate_logits": gate_logits}, {"qubit_logits": q_logits}, {"mu": mu, "log_sigma": log_sigma}, value, None, None

        trainer = PPOTrainer(
            TinyAgent(),
            env_factory=lambda mol: TinyEnv(),
            molecules=["H2"],
            device="cpu",
            max_cycles=1,
            max_steps=5,
            freeze_backbone=False,
        )
        buf = trainer._collect_rollout("H2")
        self.assertEqual(len(buf.states), 2)
        self.assertEqual(buf.states[0].numel(), TOTAL_STATE_DIM)
        self.assertAlmostEqual(float(buf.states[0][1]), 0.0)
        self.assertAlmostEqual(float(buf.states[1][1]), 1.0 / 5.0)


if __name__ == "__main__":
    unittest.main()
