#!/usr/bin/env python3
"""Thin reproducibility wrapper around scripts/run_ablation.py.

Adds a --seed flag (consumed here, stripped from argv) that seeds all RNGs
before delegating to run_ablation.main(). Everything else is passed through.

Example:
  python scripts/run_ablation_seeded.py --seed 1 --mode=full \
      --molecules=H2,LiH,HF,H2O,NH3,CH4 --bc_epochs 30 --ppo_cycles 15 \
      --device cuda:0 --out_dir outputs/phase1_seed1
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "model"))
sys.path.insert(0, str(ROOT / "scripts"))


def _pop_seed(argv):
    seed = 0
    if "--seed" in argv:
        i = argv.index("--seed")
        seed = int(argv[i + 1])
        del argv[i:i + 2]
    else:
        for j, tok in enumerate(argv):
            if tok.startswith("--seed="):
                seed = int(tok.split("=", 1)[1])
                del argv[j]
                break
    return seed


def main():
    seed = _pop_seed(sys.argv)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"[run_ablation_seeded] seed={seed}", flush=True)

    import run_ablation as ra
    ra.main()


if __name__ == "__main__":
    main()
