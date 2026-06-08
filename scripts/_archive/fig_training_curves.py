#!/usr/bin/env python3
"""Generate REAL training-curve figures from the run histories, to replace the
duplicated/stale figures (ppo_plot.jpg reused twice, bc_loss_plot.pdf mislabeled
as PPO loss). Reads <base>/seed*/{hetero,homo}_{bc,ppo}_history.json.

Outputs to <base>/analysis/:
  fig_bc_curves.pdf   - BC total + qubit-CE loss vs epoch (hetero vs homo, mean+/-band)
  fig_ppo_curves.pdf  - PPO mean reward + pg-loss vs cycle (hetero vs homo)
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"hetero": "#2ca02c", "homo": "#ff7f0e"}


def _stack(base, variant, kind, key):
    seqs = []
    for sd in sorted(glob.glob(str(Path(base) / "seed*"))):
        p = Path(sd) / f"{variant}_{kind}_history.json"
        if not p.exists():
            continue
        h = json.loads(p.read_text())
        v = h.get(key)
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            seqs.append(np.asarray(v, dtype=float))
    if not seqs:
        return None, None
    L = min(len(s) for s in seqs)
    arr = np.stack([s[:L] for s in seqs])
    return arr.mean(0), arr.std(0)


def _plot(ax, base, kind, key, xlabel, ylabel, title, logy=False):
    for variant in ("hetero", "homo"):
        m, s = _stack(base, variant, kind, key)
        if m is None:
            continue
        x = np.arange(1, len(m) + 1)
        lbl = "HeteroGNN" if variant == "hetero" else "HomoGNN (ablation)"
        ax.plot(x, m, color=C[variant], label=lbl)
        ax.fill_between(x, m - s, m + s, color=C[variant], alpha=0.2)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    args = ap.parse_args()
    outdir = Path(args.base) / "analysis"
    outdir.mkdir(parents=True, exist_ok=True)

    # BC curves
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    _plot(axs[0], args.base, "bc", "total_loss", "BC epoch", "total loss", "Behavioral cloning: total loss")
    qkey = "qubit_loss"
    _plot(axs[1], args.base, "bc", qkey, "BC epoch", "qubit cross-entropy", "Behavioral cloning: qubit selection loss")
    fig.tight_layout(); fig.savefig(outdir / "fig_bc_curves.pdf"); plt.close(fig)

    # PPO curves
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    # mean reward per cycle: history has 'mol_rewards' dict; fall back to mean over mols
    for variant in ("hetero", "homo"):
        seqs = []
        for sd in sorted(glob.glob(str(Path(args.base) / "seed*"))):
            p = Path(sd) / f"{variant}_ppo_history.json"
            if not p.exists():
                continue
            h = json.loads(p.read_text())
            mr = h.get("mol_rewards", {})
            if mr:
                mols = list(mr.values())
                L = min(len(x) for x in mols)
                seqs.append(np.mean([np.asarray(x[:L]) for x in mols], axis=0))
        if seqs:
            L = min(len(s) for s in seqs)
            arr = np.stack([s[:L] for s in seqs])
            x = np.arange(1, L + 1)
            lbl = "HeteroGNN" if variant == "hetero" else "HomoGNN (ablation)"
            axs[0].plot(x, arr.mean(0), color=C[variant], label=lbl)
            axs[0].fill_between(x, arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), color=C[variant], alpha=0.2)
    axs[0].set_xlabel("PPO cycle"); axs[0].set_ylabel("mean reward"); axs[0].set_title("PPO fine-tuning: mean reward"); axs[0].legend(fontsize=8)
    _plot(axs[1], args.base, "ppo", "pg_loss", "PPO cycle", "policy-gradient loss", "PPO fine-tuning: PG loss")
    fig.tight_layout(); fig.savefig(outdir / "fig_ppo_curves.pdf"); plt.close(fig)
    print(f"Wrote fig_bc_curves.pdf and fig_ppo_curves.pdf to {outdir}")


if __name__ == "__main__":
    main()
