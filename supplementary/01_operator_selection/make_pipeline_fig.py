#!/usr/bin/env python3
"""Generate the new Figure 1: heterogeneous-graph operator-selection pipeline.
Replaces the outdated RL-architecture diagram (arch.jpg)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(13, 4.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 4.2); ax.axis("off")

ORB = "#4C72B0"; OCC = "#55A868"; VIRT = "#DD8452"; BOX = "#F2F2F2"; EDGE = "#333333"
def box(x, y, w, h, title, lines, fc=BOX):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                 linewidth=1.3, edgecolor=EDGE, facecolor=fc, zorder=2))
    ax.text(x + w/2, y + h - 0.28, title, ha="center", va="top", fontweight="bold", fontsize=10.5, zorder=3)
    ax.text(x + w/2, y + h - 0.62, "\n".join(lines), ha="center", va="top", fontsize=8.6, zorder=3, linespacing=1.35)

def arrow(x0, x1, y=2.1):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=18,
                 linewidth=1.6, color=EDGE, zorder=1))

# 1. Molecule / Hamiltonian
box(0.15, 1.25, 2.05, 1.7, "Molecule", ["Active-space", "Hamiltonian $\\hat H$", "(STO-3G, JW)"])
arrow(2.2, 2.65)

# 2. Heterogeneous graph (with mini-diagram)
gx, gy, gw, gh = 2.65, 0.55, 3.35, 3.1
ax.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0.04,rounding_size=0.12",
             linewidth=1.3, edgecolor=EDGE, facecolor="#FAFAFA", zorder=2))
ax.text(gx + gw/2, gy + gh - 0.22, "Heterogeneous graph", ha="center", va="top", fontweight="bold", fontsize=10.5, zorder=3)
# mini graph: orb nodes bottom, occ_pair / virt_pair nodes
cx = gx + gw/2
orb_y = gy + 0.55
orbs = [(gx+0.55, orb_y), (gx+1.25, orb_y), (gx+2.1, orb_y), (gx+2.8, orb_y)]
for (ox, oy) in orbs:
    ax.add_patch(Circle((ox, oy), 0.16, facecolor=ORB, edgecolor="k", lw=0.8, zorder=4))
occ = (gx+1.0, gy+1.55); virt = (gx+2.35, gy+2.05)
ax.add_patch(Circle(occ, 0.20, facecolor=OCC, edgecolor="k", lw=0.8, zorder=4))
ax.add_patch(Circle(virt, 0.20, facecolor=VIRT, edgecolor="k", lw=0.8, zorder=4))
# member edges
for (ox, oy) in orbs[:2]:
    ax.plot([ox, occ[0]], [oy, occ[1]], color="#999", lw=0.8, zorder=3)
for (ox, oy) in orbs[2:]:
    ax.plot([ox, virt[0]], [oy, virt[1]], color="#999", lw=0.8, zorder=3)
# excitation edge occ->virt (highlight, weighted by coupling)
ax.add_patch(FancyArrowPatch(occ, virt, arrowstyle="-|>", mutation_scale=13,
             linewidth=2.4, color="#C44E52", zorder=5))
ax.text((occ[0]+virt[0])/2-0.15, (occ[1]+virt[1])/2+0.18, "$|h_{pqrs}|$", color="#C44E52", fontsize=8.5, zorder=6)
# couple edge (orb-orb, dynamic)
ax.plot([orbs[1][0], orbs[2][0]], [orb_y-0.02, orb_y-0.02], color=ORB, lw=1.2, ls=":", zorder=3)
ax.text((orbs[1][0]+orbs[2][0])/2, orb_y-0.34, "$\\langle Z_iZ_j\\rangle$", color=ORB, ha="center", fontsize=7.8, zorder=6)
# legend
ax.text(gx+0.18, gy+gh-0.55, "$\\bullet$ orb", color=ORB, fontsize=7.6, fontweight="bold")
ax.text(gx+0.95, gy+gh-0.55, "$\\bullet$ occ-pair", color=OCC, fontsize=7.6, fontweight="bold")
ax.text(gx+2.05, gy+gh-0.55, "$\\bullet$ virt-pair", color=VIRT, fontsize=7.6, fontweight="bold")
arrow(gx+gw, 6.35)

# 3. Operator-importance readout
box(6.35, 0.95, 2.75, 2.3, "Operator readout",
    ["score each operator $\\hat G$:", "$|\\langle\\psi|[\\hat H,\\hat G]|\\psi\\rangle|$",
     "$\\!\\approx$ graph coupling feature", "— coupling (training-free)", "— supervised GNN readout",
     "$O(1)$/op, no quantum evals"], fc="#EAF2FB")
arrow(9.1, 9.6)

# 4. Incremental construction
box(9.6, 1.25, 1.7, 1.7, "Incremental", ["add top-ranked", "operator;", "re-optimize", "amplitudes"])
arrow(11.3, 11.55, y=2.1)

# 5. Outcome
box(11.55, 0.75, 1.35, 2.7, "Ansatz",
    ["chemical", "accuracy;", "scales to", "$(8,8)$/16q;", "S$\\to$T$\\to$Q for", "strong corr."], fc="#EAF7EE")

ax.text(0.15, 3.95, "Heterogeneous-graph operator selection for ADAPT-style ansatz construction",
        fontsize=11.5, fontweight="bold")
plt.tight_layout()
fig.savefig("/home/ucas/workspace/quantum/figs/fig_pipeline.pdf", bbox_inches="tight", dpi=300)
print("saved figs/fig_pipeline.pdf")
