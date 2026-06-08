#!/usr/bin/env python3
"""Build the optimization-efficiency result (the heterogeneous advantage) from
sweep_opt_min/summary.json: convergence curves (FCI error vs terminal-opt
iterations, hetero vs homo) and a summary table of iterations-to-chem-acc.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/ucas/workspace/QC_base_graph/outputs/phase1_20260531_085133")
d = json.loads((BASE / "sweep_opt_min" / "summary.json").read_text())
raw = d["raw"]; vals = sorted(d["values"])
# molecules that can reach chem-acc at this operator budget (exclude C2H2_min)
mols = [m for m in raw["hetero"] if m != "C2H2_min"]
C = {"hetero": "#2ca02c", "homo": "#ff7f0e"}

def mean_err(variant, mol, v):
    lst = raw[variant][mol].get(str(v), [])
    es = [e for e, _ in lst]
    return float(np.mean(es)) if es else np.nan

# aggregate convergence curve (mean over molecules) + summary
outdir = BASE / "analysis"; outdir.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for variant in ("hetero", "homo"):
    ys = [np.nanmean([mean_err(variant, m, v) for m in mols]) for v in vals]
    ax.plot(vals, ys, "o-", color=C[variant], label=("HeteroGNN" if variant == "hetero" else "HomoGNN (ablation)"))
ax.axhline(1.6, ls="--", color="k", lw=1, label="chemical accuracy (1.6 mHa)")
ax.set_yscale("log"); ax.set_xlabel("terminal-optimization iterations")
ax.set_ylabel("mean abs. error vs FCI (mHa)")
ax.set_title("Optimization efficiency: hetero reaches chem-acc in fewer iterations")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(outdir / "fig_opt_efficiency.pdf"); plt.close(fig)

# summary table
print("molecule, hetero_iters, homo_iters")
hsum = []; osum = []
for m in mols:
    he = next((v for v in vals if all(c for _, c in raw["hetero"][m].get(str(v), [(0, False)]))), None)
    ho = next((v for v in vals if all(c for _, c in raw["homo"][m].get(str(v), [(0, False)]))), None)
    if he is not None: hsum.append(he)
    if ho is not None: osum.append(ho)
    print(f"  {m.replace('_min',''):8s} hetero={he} homo={ho}")
print(f"\nMean iters-to-chem-acc (excl C2H2): hetero={np.mean(hsum):.2f}  homo={np.mean(osum):.2f}")
print(f"Wrote {outdir}/fig_opt_efficiency.pdf")
