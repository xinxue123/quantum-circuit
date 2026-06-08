#!/usr/bin/env python3
"""Convergence-curve figure for the 20-qubit (10,10) budget-relaxation study.
Plots whichever curve_*.json files are present (coupling readout; later overlays
the learned readout and a second molecule)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B = Path("/home/ucas/workspace/QC_base_graph/outputs/phase1_20260531_085133")
OUT = Path("/home/ucas/workspace/quantum/figs/fig_curve20q.pdf")
SERIES = [  # (filename, label, color, marker)
    ("curve_C2H6_1010.json",        "C$_2$H$_6$, coupling readout",  "#4C72B0", "o"),
    ("curve_C2H6_learned_1010.json","C$_2$H$_6$, learned readout",   "#C44E52", "s"),
    ("curve_C2H4_1010.json",        "C$_2$H$_4$, coupling readout",  "#55A868", "^"),
]
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for fn, lab, col, mk in SERIES:
    p = B / fn
    if not p.exists():
        continue
    d = json.load(open(p))
    xs = [c[0] for c in d["curve"]]; ys = [c[1] for c in d["curve"]]
    ax.plot(xs, ys, "-", color=col, lw=1.4, marker=mk, ms=3, markevery=8, label=lab)
ax.axhline(1.6, ls="--", color="k", lw=1.0)
ax.text(2, 1.75, "chemical accuracy (1.6 mHa)", fontsize=8.0)
ax.set_yscale("log")
ax.set_xlabel("Number of operators")
ax.set_ylabel("Absolute error to FCI (mHa)")
ax.set_title("Budget relaxation at the $(10,10)$ active space (20 qubits)", fontsize=10)
ax.legend(fontsize=8.0, frameon=False)
ax.grid(True, which="both", ls=":", alpha=0.4)
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print("saved", OUT)
