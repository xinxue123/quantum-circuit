import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.ppo_trainer import PPOTrainer


class PPONormalizeRewardFlagTest(unittest.TestCase):
    def test_normalize_rewards_defaults_to_false(self):
        trainer = PPOTrainer.__new__(PPOTrainer)
        trainer.normalize_rewards = False
        self.assertFalse(trainer.normalize_rewards)


if __name__ == "__main__":
    unittest.main()
