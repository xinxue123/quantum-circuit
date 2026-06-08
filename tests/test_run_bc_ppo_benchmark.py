import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark import run_bc_ppo_benchmark as bench


class RunPPOStageCheckpointSelectionTest(unittest.TestCase):
    def test_run_ppo_stage_prefers_best_checkpoint_for_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol_dir = Path(tmp)
            best_ckpt = protocol_dir / "hetero_ppo.pt"
            final_ckpt = protocol_dir / "hetero_ppo_final.pt"
            best_ckpt.write_text("best", encoding="utf-8")
            final_ckpt.write_text("final", encoding="utf-8")

            args = types.SimpleNamespace(
                device="cpu",
                ppo_lr=1e-4,
                ppo_cycles=3,
                ppo_eval_interval=5,
                max_steps=2,
            )

            fake_history = {
                "mol_rewards": {
                    "H2O": [0.1, 0.2, 0.3],
                    "CH4": [0.0, 0.1, 0.2],
                }
            }

            class FakeCritic:
                def __init__(self, *args, **kwargs):
                    pass

                def to(self, device):
                    return self

            class FakePPOTrainer:
                def __init__(self, *args, **kwargs):
                    self.save_path = kwargs.get("save_path")

                def train(self):
                    return fake_history

            with mock.patch.object(bench, "load_agent", return_value=object()), \
                 mock.patch.dict(sys.modules, {
                     "models": types.SimpleNamespace(Critic=FakeCritic),
                     "training": types.SimpleNamespace(PPOTrainer=FakePPOTrainer),
                 }, clear=False):
                result = bench.run_ppo_stage(
                    mode_name="hetero",
                    hetero_mode=True,
                    train_molecules=["H2O", "CH4"],
                    eval_molecules=["H2O", "CH4"],
                    bc_checkpoint="dummy_bc.pt",
                    args=args,
                    protocol_dir=protocol_dir,
                    shared_ham_graphs=None,
                )

            self.assertEqual(result["checkpoint"], str(best_ckpt))
            self.assertEqual(result["final_checkpoint"], str(final_ckpt))
            self.assertEqual(
                result["eval_checkpoint"],
                str(best_ckpt),
                "PPO evaluation should use the best checkpoint, not the final checkpoint.",
            )

            history_path = protocol_dir / "hetero_ppo_history.json"
            self.assertTrue(history_path.exists())
            saved = json.loads(history_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, fake_history)


if __name__ == "__main__":
    unittest.main()
