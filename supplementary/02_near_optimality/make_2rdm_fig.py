#!/usr/bin/env python3
"""Figure: (a) the operator-selection information ceiling on the (6,6) set -- even the exact
2-RDM barely improves on the free coupling readout; (b) tensor-network (low-rank) truncation
of the exact 2-RDM degrades selection below the free readout until near-full rank."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
FIGS = "/home/ucas/workspace/quantum/figs/"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
GREEN, BLUE, ORANGE, RED, INK = "#4C9A5E", "#3B6CB7", "#E08A3C", "#C0392B", "#2B2B2B"

fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.4, 3.1))

# ---- (a) information ceiling (30-molecule (6,6) set) ----
labels = ["ADAPT\ngradient", "exact\n2-RDM", "MP2\n2-RDM", "coupling\n(free)"]
vals   = [7.63, 7.90, 8.23, 8.23]
cost   = ["re-screen", "classical\nsolve", "free", "free"]
cols   = [RED, ORANGE, BLUE, GREEN]
x = np.arange(4)
bars = axa.bar(x, vals, color=cols, width=0.68, edgecolor="white", zorder=3)
for xi, v, c in zip(x, vals, cost):
    axa.text(xi, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK)
    axa.text(xi, 0.4, c, ha="center", va="bottom", fontsize=7.2, color="white", fontweight="bold")
axa.axhline(8.23, ls=":", color=GREEN, lw=1.2, zorder=2)
axa.set_xticks(x); axa.set_xticklabels(labels, fontsize=8)
axa.set_ylim(0, 9.4); axa.set_ylabel("mean operators to chem. acc.")
axa.set_title("(a) Information ceiling  $(6,6)$, 30 molecules", fontsize=9, fontweight="bold")
axa.spines[["top", "right"]].set_visible(False)

# ---- (b) tensor-network low-rank truncation (held-out (6,6) subset) ----
ranks = np.array([1, 2, 4, 8, 16, 32, 66])
ops   = np.array([18.65, 12.85, 12.10, 9.90, 7.55, 7.55, 7.55])
coup, exact = 9.15, 7.55
ratio = ops / coup
axb.axhspan(1.0, ratio.max() * 1.05, color=RED, alpha=0.07, zorder=0)
axb.plot(ranks, ratio, "-o", color=ORANGE, lw=2.0, ms=5, zorder=4, label="rank-$r$ 2-RDM")
axb.axhline(1.0, ls="--", color=GREEN, lw=1.4, label="coupling (free)")
axb.axhline(exact / coup, ls="--", color=INK, lw=1.2, label="exact 2-RDM")
axb.set_xscale("log", base=2); axb.set_xticks(ranks); axb.set_xticklabels(ranks)
axb.set_xlabel("tensor-network rank $r$  (of 66)")
axb.set_ylabel("operators / coupling readout")
axb.set_title("(b) Tensor-network truncation (held-out)", fontsize=9, fontweight="bold")
axb.spines[["top", "right"]].set_visible(False)
axb.text(1.15, 1.9, "compression\n$\\rightarrow$ worse than\nfree readout", fontsize=7.2, color=RED, va="center")
axb.legend(fontsize=7.2, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIGS + "fig_2rdm.pdf", bbox_inches="tight")
print("saved fig_2rdm.pdf")
