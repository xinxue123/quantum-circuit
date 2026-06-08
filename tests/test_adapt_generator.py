import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODEL = SRC / "model"
for path in (SRC, MODEL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def test_h2o_generator_uses_full_active_electron_hf_state():
    from benchmark.reference_energies import get_reference_energy
    from model.generate_adapt_trajectories import MOLECULE_DB, generate_adapt_trajectory

    info = MOLECULE_DB["H2O"]
    trajectories, energies = generate_adapt_trajectory(
        info["symbols"],
        info["geom"],
        info["active_e"],
        info["n_orbs"],
        max_steps=1,
        seed=123,
        n_trajs=1,
        screening_steps=5,
        vqe_steps=10,
    )

    assert trajectories
    assert energies
    # Regression guard: the previous active_e//2 bug produced ~31 mHa H2O
    # errors even for the first selected excitation.  The corrected 4-electron
    # active-space HF state should immediately enter the low-mHa regime.
    err_mha = abs(min(energies) - get_reference_energy("H2O")) * 1000.0
    assert err_mha < 10.0


def test_generator_serializes_reoptimized_prefix_parameters():
    from model.generate_adapt_trajectories import MOLECULE_DB, generate_adapt_trajectory

    info = MOLECULE_DB["CH4"]
    trajectories, _ = generate_adapt_trajectory(
        info["symbols"],
        info["geom"],
        info["active_e"],
        info["n_orbs"],
        max_steps=2,
        seed=456,
        n_trajs=1,
        screening_steps=3,
        vqe_steps=5,
    )

    assert trajectories
    if len(trajectories[0]) >= 2:
        first_phi_after_prefix_reopt = trajectories[0][0]["gate"]["phi"]
        assert isinstance(first_phi_after_prefix_reopt, float)
