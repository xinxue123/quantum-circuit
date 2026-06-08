import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.ppo_trainer import PPOTrainer, RolloutBuffer


class RewardNormalizationTest(unittest.TestCase):
    def test_rollout_buffer_can_use_normalized_rewards(self):
        buf = RolloutBuffer("H2O")
        buf.rewards = [2.0, 4.0]
        buf.values = [0.0, 0.0]
        buf.dones = [False, True]
        buf.normalized_rewards = [-1.0, 1.0]

        _returns, advs = buf.compute_returns(use_normalized_rewards=True)

        self.assertEqual(len(advs), 2)
        self.assertGreater(advs[1], advs[0])

    def test_trainer_tracks_reward_stats_per_molecule(self):
        trainer = PPOTrainer.__new__(PPOTrainer)
        trainer.reward_stats = {}

        PPOTrainer._update_reward_stats(trainer, "H2O", [1.0, 3.0])
        PPOTrainer._update_reward_stats(trainer, "CH4", [10.0])

        self.assertIn("H2O", trainer.reward_stats)
        self.assertIn("CH4", trainer.reward_stats)
        self.assertNotEqual(trainer.reward_stats["H2O"]["mean"], trainer.reward_stats["CH4"]["mean"])

    def test_reward_normalization_uses_per_molecule_stats(self):
        trainer = PPOTrainer.__new__(PPOTrainer)
        trainer.reward_stats = {}
        PPOTrainer._update_reward_stats(trainer, "H2O", [1.0, 3.0])

        normed = PPOTrainer._normalize_rewards(trainer, "H2O", [1.0, 3.0])

        self.assertEqual(len(normed), 2)
        self.assertAlmostEqual(sum(normed), 0.0, places=6)
        self.assertLess(normed[0], normed[1])


if __name__ == "__main__":
    unittest.main()
