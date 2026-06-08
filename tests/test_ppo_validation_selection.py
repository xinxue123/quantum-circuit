import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.ppo_trainer import PPOTrainer


class TinyAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_head = nn.Linear(2, 2)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class PPOValidationSelectionTest(unittest.TestCase):
    def test_train_records_eval_mean_reward_and_uses_it_for_selection(self):
        agent = TinyAgent()
        with tempfile.TemporaryDirectory() as td:
            save_path = str(Path(td) / "best.pt")
            trainer = PPOTrainer(
                agent=agent,
                env_factory=lambda mol: object(),
                molecules=["H2O"],
                device="cpu",
                max_cycles=2,
                eval_interval=1,
                save_path=save_path,
                eval_molecules=["H2O"],
                eval_episodes=1,
                freeze_backbone=False,
            )

            class DummyBuf:
                rewards = [0.1]
                mol = "H2O"
                states = []
                gate_logits = []
                q_logits = []
                gate_acts = []
                edge_acts = []
                phi_acts = []
                graphs = []

            buf = DummyBuf()

            with mock.patch.object(trainer, "_collect_rollout", side_effect=[buf, buf]), \
                 mock.patch.object(trainer, "_ppo_update", return_value={"pg_loss": 0.0, "v_loss": 0.0, "ent": 0.0}), \
                 mock.patch.object(trainer, "_evaluate_current_policy", side_effect=[0.2, 0.1]), \
                 mock.patch("training.ppo_trainer.torch.save") as save_mock:
                history = trainer.train()

            self.assertEqual(history["eval_mean_reward"], [0.2, 0.1])
            self.assertTrue(save_mock.called)
            first_save_path = save_mock.call_args_list[0].args[1]
            self.assertTrue(first_save_path.endswith("best.pt"))


if __name__ == "__main__":
    unittest.main()
