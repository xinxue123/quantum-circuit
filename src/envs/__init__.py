"""
VQE environment package.
Re-exports from the existing gym_env_adapt module (backward compat).
"""

import sys
from pathlib import Path

# Add old model path for imports
_model_path = Path(__file__).resolve().parent.parent / "model"
if str(_model_path) not in sys.path:
    sys.path.insert(0, str(_model_path))

try:
    from gym_env_adapt import VQEAnsatzEnv
    __all__ = ["VQEAnsatzEnv"]
except ImportError:
    pass
