#!/usr/bin/env python3
"""Vivid, engaging architectural diagrams with unobscured annotations:
 - figs/fig_pipeline.pdf        (operator-selection pipeline, Fig. 1)
 - figs/hetero_structure.pdf    (heterogeneous-graph structure)
 - figs/hetero_msgpass.pdf      (typed message passing)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Patch
import numpy as np
FIGS = "/home/ucas/workspace/quantum/figs/"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
ORB, OCC, VIRT, EXC, INK = "#3B6CB7", "#4C9A5E", "#E08A3C", "#C0392B", "#2B2B2B"

def lbl(ax, x, y, t, **k):  # label with white halo so it is never obscured
    ax.text(x, y, t, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
            zorder=20, **k)

# ================= Fig 1: pipeline =================
fig, ax = plt.subplots(figsize=(13.2, 4.6)); ax.set_xlim(0, 13.2); ax.set_ylim(0, 4.6); ax.axis("off")
def box(x, y, w, h, title, lines, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.16",
                 lw=2.2, edgecolor=ec, facecolor=fc, zorder=2, mutation_aspect=1))
    ax.text(x + w/2, y + h - 0.30, title, ha="center", va="top", fontweight="bold", fontsize=11, color=ec, zorder=4)
    ax.text(x + w/2, y + h - 0.70, "\n".join(lines), ha="center", va="top", fontsize=8.8, color=INK, zorder=4, linespacing=1.45)
def arrow(x0, x1, y=2.05):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=24, lw=2.6, color="#555", zorder=1))

ax.text(0.1, 4.42, "Heterogeneous-graph operator selection for ADAPT-style ansatz construction",
        fontsize=12.5, fontweight="bold", color=INK)
box(0.15, 1.25, 1.95, 1.7, "Molecule", ["active-space", "Hamiltonian $\\hat H$", "(STO-3G / cc-pVDZ,", "JW / BK / parity)"], "#EAF1FB", ORB)
arrow(2.1, 2.55)
# graph stage with inset
gx, gy, gw, gh = 2.55, 0.55, 3.5, 3.15
ax.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0.05,rounding_size=0.16", lw=2.2, edgecolor="#6C7A89", facecolor="#F7F9FB", zorder=2))
ax.text(gx + gw/2, gy + gh - 0.26, "Heterogeneous graph", ha="center", va="top", fontweight="bold", fontsize=11, color="#5D6D7E", zorder=4)
orbs = [(gx+0.6, gy+0.62), (gx+1.35, gy+0.62), (gx+2.15, gy+0.62), (gx+2.9, gy+0.62)]
for (ox, oy) in orbs:
    ax.add_patch(Circle((ox, oy), 0.17, facecolor=ORB, edgecolor="white", lw=1.4, zorder=6))
occ = (gx+1.0, gy+1.7); virt = (gx+2.5, gy+2.25)
ax.add_patch(Circle(occ, 0.22, facecolor=OCC, edgecolor="white", lw=1.6, zorder=6))
ax.add_patch(Circle(virt, 0.22, facecolor=VIRT, edgecolor="white", lw=1.6, zorder=6))
for o in orbs[:2]: ax.plot([o[0], occ[0]], [o[1], occ[1]], color="#B0B6BA", lw=1.1, zorder=3)
for o in orbs[2:]: ax.plot([o[0], virt[0]], [o[1], virt[1]], color="#B0B6BA", lw=1.1, zorder=3)
ax.plot([orbs[1][0], orbs[2][0]], [orbs[1][1]-0.02, orbs[2][1]-0.02], color=ORB, lw=1.4, ls=":", zorder=3)
lbl(ax, (orbs[1][0]+orbs[2][0])/2, orbs[1][1]-0.36, "$\\langle \\hat Z_i\\hat Z_j\\rangle$", color=ORB, ha="center", fontsize=8)
ax.add_patch(FancyArrowPatch(occ, virt, arrowstyle="-|>", mutation_scale=15, lw=3.0, color=EXC, zorder=5))
lbl(ax, (occ[0]+virt[0])/2-0.05, (occ[1]+virt[1])/2+0.22, "$|h_{pqrs}|$", color=EXC, ha="center", fontsize=9, fontweight="bold")
for (cx, t, c) in [(gx+0.2, "orb", ORB), (gx+1.05, "occ-pair", OCC), (gx+2.25, "virt-pair", VIRT)]:
    ax.add_patch(Circle((cx+0.06, gy+gh-0.62), 0.07, facecolor=c, edgecolor="none", zorder=6))
    ax.text(cx+0.2, gy+gh-0.62, t, color=c, fontsize=7.8, fontweight="bold", va="center")
arrow(gx+gw, 6.45)
box(6.45, 0.95, 2.75, 2.35, "Operator readout", ["score each $\\hat G$:", "$|\\langle\\psi|[\\hat H,\\hat G]|\\psi\\rangle|$", "$\\approx$ graph coupling", "• coupling (training-free)", "• supervised / residual", "$O(1)$/op, no quantum eval"], "#FBEEE9", EXC)
arrow(9.2, 9.7)
box(9.7, 1.25, 1.7, 1.7, "Incremental", ["add top-ranked", "operator;", "re-optimize", "amplitudes"], "#FFF6E9", "#B9770E")
arrow(11.4, 11.65)
box(11.65, 0.7, 1.4, 2.75, "Ansatz", ["chemical", "accuracy;", "scales to", "$(8,8)$ / $20$q;", "S$\\to$T$\\to$Q for", "strong corr."], "#EAF6EE", OCC)
fig.savefig(FIGS + "fig_pipeline.pdf", bbox_inches="tight"); plt.close(fig)

# ================= hetero_structure =================
fig, ax = plt.subplots(figsize=(5.4, 4.0)); ax.set_xlim(0, 5.4); ax.set_ylim(0, 4.0); ax.axis("off")
ax.text(2.7, 3.85, "Heterogeneous graph structure", ha="center", fontweight="bold", fontsize=11, color=INK)
orbs = [(0.7, 0.7), (1.7, 0.7), (3.5, 0.7), (4.5, 0.7)]
olabels = ["$\\phi_1$", "$\\phi_2$", "$\\phi_3$", "$\\phi_4$"]
for (ox, oy), ol in zip(orbs, olabels):
    ax.add_patch(Circle((ox, oy), 0.26, facecolor=ORB, edgecolor="white", lw=2, zorder=6))
    ax.text(ox, oy, ol, ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=7)
occ = (1.2, 2.1); virt = (4.0, 2.1)
ax.add_patch(Circle(occ, 0.34, facecolor=OCC, edgecolor="white", lw=2.2, zorder=6)); ax.text(*occ, "occ\npair", ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=7)
ax.add_patch(Circle(virt, 0.34, facecolor=VIRT, edgecolor="white", lw=2.2, zorder=6)); ax.text(*virt, "virt\npair", ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=7)
for o in orbs[:2]: ax.plot([o[0], occ[0]], [o[1], occ[1]], color="#AEB6BD", lw=1.6, zorder=3)
for o in orbs[2:]: ax.plot([o[0], virt[0]], [o[1], virt[1]], color="#AEB6BD", lw=1.6, zorder=3)
ax.plot([orbs[1][0], orbs[2][0]], [0.7, 0.7], color=ORB, lw=1.8, ls=":", zorder=3)
lbl(ax, 2.6, 0.7, "couple  $\\langle \\hat Z_i\\hat Z_j\\rangle$", color=ORB, ha="center", fontsize=8)
ax.add_patch(FancyArrowPatch(occ, virt, arrowstyle="-|>", mutation_scale=18, lw=3.4, color=EXC, zorder=5))
lbl(ax, 2.6, 2.32, "excitation edge  $|h_{pqrs}|$", color=EXC, ha="center", fontsize=8.5, fontweight="bold")
lbl(ax, 0.95, 1.4, "member", color="#7F8C8D", ha="center", fontsize=7.5)
leg = [Patch(fc=ORB, label="orbital (qubit)"), Patch(fc=OCC, label="occupied pair"), Patch(fc=VIRT, label="virtual pair")]
ax.legend(handles=leg, loc="lower center", ncol=3, fontsize=7.6, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.savefig(FIGS + "hetero_structure.pdf", bbox_inches="tight"); plt.close(fig)

# ================= hetero_msgpass =================
fig, ax = plt.subplots(figsize=(5.4, 4.2)); ax.set_xlim(0, 5.4); ax.set_ylim(-0.15, 4.0); ax.axis("off")
ax.text(2.7, 3.85, "Typed message passing", ha="center", fontweight="bold", fontsize=11, color=INK)
center = (2.7, 2.05)
ax.add_patch(Circle(center, 0.42, facecolor="#34495E", edgecolor="white", lw=2.2, zorder=6))
ax.text(center[0], center[1], "node\n$h_v$", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold", zorder=7)
srcs = [((0.8, 3.15), OCC, "occ\npair", "$\\psi_{\\mathrm{member}}$"),
        ((4.6, 3.15), VIRT, "virt\npair", "$\\psi_{\\mathrm{exc}}$"),
        ((0.8, 1.0), ORB, "orb", "$\\psi_{\\mathrm{couple}}$"),
        ((4.6, 1.0), ORB, "orb", "$\\psi_{\\mathrm{member}}$")]
for (pos, c, name, fn) in srcs:
    ax.add_patch(Circle(pos, 0.36, facecolor=c, edgecolor="white", lw=2, zorder=6))
    ax.text(pos[0], pos[1], name, ha="center", va="center", color="white", fontsize=7.6, fontweight="bold", zorder=7, linespacing=0.95)
    ax.add_patch(FancyArrowPatch(pos, center, arrowstyle="-|>", mutation_scale=16, lw=2.4, color=c,
                 connectionstyle="arc3,rad=0.12", zorder=4))
    mx, my = (pos[0]+center[0])/2, (pos[1]+center[1])/2
    lbl(ax, mx, my, fn, color=c, ha="center", fontsize=8)
ax.text(2.7, 0.05, "distinct update function per edge type", ha="center", fontsize=8.6, color=INK, style="italic")
fig.savefig(FIGS + "hetero_msgpass.pdf", bbox_inches="tight"); plt.close(fig)
print("regenerated: fig_pipeline.pdf, hetero_structure.pdf, hetero_msgpass.pdf")
