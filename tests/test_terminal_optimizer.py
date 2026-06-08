import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODEL = SRC / "model"
for path in (SRC, MODEL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def test_terminal_optimizer_supports_bfgs_on_quadratic():
    from gym_env_adapt import optimize_terminal_parameters

    def cost(x):
        x = np.asarray(x, dtype=float)
        return float((x[0] - 1.25) ** 2 + 0.5)

    result = optimize_terminal_parameters(cost, np.array([0.0]), method="BFGS", maxiter=80)

    assert result["method"] == "BFGS"
    assert result["energy"] < 0.500001
    assert abs(result["theta"][0] - 1.25) < 1e-3
    assert result["nit"] >= 0


def test_terminal_optimizer_adam_keeps_existing_interface():
    from gym_env_adapt import optimize_terminal_parameters

    def cost(x):
        x = np.asarray(x, dtype=float)
        return float((x[0] + 0.75) ** 2)

    result = optimize_terminal_parameters(cost, np.array([0.0]), method="adam", maxiter=60, adam_stepsize=0.1)

    assert result["method"] == "adam"
    assert result["energy"] < 1e-3
    assert abs(result["theta"][0] + 0.75) < 5e-2
