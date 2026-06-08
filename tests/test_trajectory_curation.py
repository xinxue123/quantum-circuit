import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.curate_expert_dataset import curate_records, split_flat_trajectories


def test_split_flat_trajectories_on_step_reset():
    records = [
        {"mol": "H2", "step": 0, "energy": -1.0},
        {"mol": "H2", "step": 1, "energy": -1.1},
        {"mol": "H2", "step": 0, "energy": -1.2},
        {"mol": "H2", "step": 1, "energy": -1.3},
        {"mol": "H2", "step": 2, "energy": -1.4},
    ]
    segments = split_flat_trajectories(records)
    assert [len(seg) for seg in segments] == [2, 3]
    assert segments[0][-1]["energy"] == -1.1
    assert segments[1][-1]["energy"] == -1.4


def test_curate_records_keeps_lowest_final_error_and_annotates_metadata():
    records = [
        {"type": "DoubleExcitation", "wires": [0, 1, 2, 3], "phi": 0.1, "mol": "H2", "step": 0, "energy": -0.8, "delta_E": 0.0},
        {"type": "DoubleExcitation", "wires": [0, 1, 2, 3], "phi": 0.2, "mol": "H2", "step": 1, "energy": -0.9, "delta_E": 0.1},
        {"type": "DoubleExcitation", "wires": [0, 1, 2, 3], "phi": 0.3, "mol": "H2", "step": 0, "energy": -0.95, "delta_E": 0.0},
        {"type": "DoubleExcitation", "wires": [0, 1, 2, 3], "phi": 0.4, "mol": "H2", "step": 1, "energy": -1.001, "delta_E": 0.051},
    ]
    curated, summary = curate_records(records, mol="H2", reference_energy=-1.0, topk_per_mol=1)
    assert len(curated) == 2
    assert summary["num_trajectories_input"] == 2
    assert summary["num_trajectories_kept"] == 1
    assert summary["best_final_error_mha"] == 1.0
    assert all(step["trajectory_rank"] == 0 for step in curated)
    assert all(step["final_error_mha"] == 1.0 for step in curated)
    assert curated[-1]["energy"] == -1.001
