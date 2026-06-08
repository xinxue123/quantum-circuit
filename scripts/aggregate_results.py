#!/usr/bin/env python3
"""Aggregate Phase-1 ablation + extrapolation results across seeds into
paper-ready tables (CSV/JSON), figures (PDF), and LaTeX snippets.

Reads, under --base:
  seed*/fci_bc_ablation.json      (BC checkpoints, ID molecules)
  seed*/fci_ppo_ablation.json     (PPO checkpoints, ID molecules)
  seed*/fci_extrapolation.json    (PPO checkpoints, larger OOD molecules)
  seed*/{hetero,homo}_bc_history.json

Writes, under --base/analysis/:
  ablation_summary.{csv,json}, extrapolation_summary.{csv,json},
  bc_loss_summary.csv, fig1_ablation.pdf, fig_extrapolation.pdf,
  latex_snippets.tex
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHEM = 1.6  # mHa


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def collect(base, fname, metric="err_post_mHa"):
    """Return dict[variant][mol] -> list over seeds of metric, plus chem_acc."""
    vals = defaultdict(lambda: defaultdict(list))
    chem = defaultdict(lambda: defaultdict(list))
    rec = defaultdict(lambda: defaultdict(list))
    for sd in sorted(glob.glob(str(Path(base) / "seed*"))):
        d = _load(Path(sd) / fname)
        if not d:
            continue
        for variant, md in d.get("results", {}).items():
            for mol, r in md.items():
                vals[variant][mol].append(r.get(metric, float("nan")))
                chem[variant][mol].append(1.0 if r.get("chem_acc_post") else 0.0)
                rec[variant][mol].append(r.get("corr_recovery_post", float("nan")))
    return vals, chem, rec


def ms(xs):
    xs = [x for x in xs if x == x]  # drop nan
    if not xs:
        return float("nan"), float("nan"), 0
    return float(np.mean(xs)), float(np.std(xs)), len(xs)


def bc_loss_summary(base):
    """Final-epoch loss components per variant, mean+/-std across seeds."""
    out = defaultdict(lambda: defaultdict(list))
    for sd in sorted(glob.glob(str(Path(base) / "seed*"))):
        for variant in ("hetero", "homo"):
            h = _load(Path(sd) / f"{variant}_bc_history.json")
            if not h:
                continue
            for key in h:
                seq = h[key]
                if isinstance(seq, list) and seq and isinstance(seq[-1], (int, float)):
                    out[variant][key].append(float(seq[-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    args = ap.parse_args()
    base = Path(args.base)
    outdir = base / "analysis"
    outdir.mkdir(parents=True, exist_ok=True)

    # ── Ablation (ID molecules): BC and PPO; post + pre(structural) ───────
    bc_vals, bc_chem, _ = collect(base, "fci_bc_ablation.json", "err_post_mHa")
    ppo_vals, ppo_chem, _ = collect(base, "fci_ppo_ablation.json", "err_post_mHa")
    bc_pre, _, _ = collect(base, "fci_bc_ablation.json", "err_pre_mHa")
    ppo_pre, _, _ = collect(base, "fci_ppo_ablation.json", "err_pre_mHa")
    pre_map = {"bc": bc_pre, "ppo": ppo_pre}

    id_mols = sorted(set(list(ppo_vals.get("hetero", {}).keys())
                         + list(bc_vals.get("hetero", {}).keys())))
    abl_rows = []
    for mol in id_mols:
        row = {"molecule": mol}
        for stage, vals, chem in [("bc", bc_vals, bc_chem), ("ppo", ppo_vals, ppo_chem)]:
            for variant in ("hetero", "homo"):
                m, s, n = ms(vals.get(variant, {}).get(mol, []))
                ca, _, _ = ms(chem.get(variant, {}).get(mol, []))
                pm, ps, _ = ms(pre_map[stage].get(variant, {}).get(mol, []))
                row[f"{stage}_{variant}_err_mHa_mean"] = m
                row[f"{stage}_{variant}_err_mHa_std"] = s
                row[f"{stage}_{variant}_chemacc"] = ca
                row[f"{stage}_{variant}_pre_mHa_mean"] = pm
                row[f"{stage}_{variant}_pre_mHa_std"] = ps
        abl_rows.append(row)

    # aggregate (mean over molecules) per stage/variant
    def agg(stage, variant, field="err"):
        if field == "err":
            xs = [r[f"{stage}_{variant}_err_mHa_mean"] for r in abl_rows]
        else:
            xs = [r[f"{stage}_{variant}_chemacc"] for r in abl_rows]
        xs = [x for x in xs if x == x]
        return float(np.mean(xs)) if xs else float("nan")

    summary = {
        "id_molecules": id_mols,
        "rows": abl_rows,
        "aggregate": {
            f"{stage}_{variant}_mean_err_mHa": agg(stage, variant)
            for stage in ("bc", "ppo") for variant in ("hetero", "homo")
        },
        "aggregate_chemacc": {
            f"{stage}_{variant}_chemacc_rate": agg(stage, variant, "chem")
            for stage in ("bc", "ppo") for variant in ("hetero", "homo")
        },
    }
    (outdir / "ablation_summary.json").write_text(json.dumps(summary, indent=2))
    with open(outdir / "ablation_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(abl_rows[0].keys()) if abl_rows else ["molecule"])
        w.writeheader()
        w.writerows(abl_rows)

    # ── Extrapolation (OOD larger molecules), PPO ─────────────────────────
    ex_vals, ex_chem, ex_rec = collect(base, "fci_extrapolation.json")
    ood_mols = sorted(set(ex_vals.get("hetero", {}).keys()))
    ex_rows = []
    for mol in ood_mols:
        row = {"molecule": mol}
        for variant in ("hetero", "homo"):
            m, s, n = ms(ex_vals.get(variant, {}).get(mol, []))
            ca, _, _ = ms(ex_chem.get(variant, {}).get(mol, []))
            rc, _, _ = ms(ex_rec.get(variant, {}).get(mol, []))
            row[f"{variant}_err_mHa_mean"] = m
            row[f"{variant}_err_mHa_std"] = s
            row[f"{variant}_chemacc"] = ca
            row[f"{variant}_recovery_pct"] = rc * 100.0
        ex_rows.append(row)
    (outdir / "extrapolation_summary.json").write_text(
        json.dumps({"ood_molecules": ood_mols, "rows": ex_rows}, indent=2))
    if ex_rows:
        with open(outdir / "extrapolation_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ex_rows[0].keys()))
            w.writeheader()
            w.writerows(ex_rows)

    # ── BC loss summary ───────────────────────────────────────────────────
    bls = bc_loss_summary(base)
    with open(outdir / "bc_loss_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "component", "final_mean", "final_std", "n_seeds"])
        for variant, comp in bls.items():
            for key, xs in comp.items():
                m, s, n = ms(xs)
                w.writerow([variant, key, m, s, n])

    # ── Figure 1: ablation bar — PRE-opt structural error (discriminating) ─
    if id_mols:
        x = np.arange(len(id_mols))
        wbar = 0.35
        het = [next((r["ppo_hetero_pre_mHa_mean"] for r in abl_rows if r["molecule"] == m), np.nan) for m in id_mols]
        hom = [next((r["ppo_homo_pre_mHa_mean"] for r in abl_rows if r["molecule"] == m), np.nan) for m in id_mols]
        het_e = [next((r["ppo_hetero_pre_mHa_std"] for r in abl_rows if r["molecule"] == m), 0) for m in id_mols]
        hom_e = [next((r["ppo_homo_pre_mHa_std"] for r in abl_rows if r["molecule"] == m), 0) for m in id_mols]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(x - wbar/2, het, wbar, yerr=het_e, capsize=3, label="HeteroGNN (ours)", color="#2ca02c")
        ax.bar(x + wbar/2, hom, wbar, yerr=hom_e, capsize=3, label="HomoGNN (ablation)", color="#ff7f0e")
        ax.set_xticks(x); ax.set_xticklabels(id_mols, rotation=0)
        ax.set_ylabel("pre-optimization structural error vs FCI (mHa)")
        ax.set_title("Ablation: circuit-structure quality (pre-opt), BC$\\to$PPO, 3 seeds")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / "fig1_ablation.pdf")
        plt.close(fig)

    # ── Figure: extrapolation ─────────────────────────────────────────────
    if ood_mols:
        x = np.arange(len(ood_mols)); wbar = 0.35
        het = [next((r["hetero_err_mHa_mean"] for r in ex_rows if r["molecule"] == m), np.nan) for m in ood_mols]
        hom = [next((r["homo_err_mHa_mean"] for r in ex_rows if r["molecule"] == m), np.nan) for m in ood_mols]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(x - wbar/2, het, wbar, label="HeteroGNN (ours)", color="#2ca02c")
        ax.bar(x + wbar/2, hom, wbar, label="HomoGNN (ablation)", color="#ff7f0e")
        ax.axhline(CHEM, ls="--", color="k", lw=1, label="chemical accuracy (1.6 mHa)")
        ax.set_yscale("log")
        ax.set_xticks(x); ax.set_xticklabels(ood_mols, rotation=30, ha="right")
        ax.set_ylabel("abs. energy error vs FCI (mHa)")
        ax.set_title("Extrapolation to larger (held-out) molecules")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / "fig_extrapolation.pdf")
        plt.close(fig)

    # ── LaTeX snippets ────────────────────────────────────────────────────
    lines = ["% Auto-generated ablation/extrapolation numbers", ""]
    ag = summary["aggregate"]; ac = summary["aggregate_chemacc"]
    lines.append("% Aggregate mean abs. error vs FCI (mHa), over ID molecules:")
    for k, v in ag.items():
        lines.append(f"%   {k} = {v:.3f}")
    for k, v in ac.items():
        lines.append(f"%   {k} = {v:.3f}")
    (outdir / "latex_snippets.tex").write_text("\n".join(lines))

    # pre-opt aggregate (structural)
    def agg_pre(stage, variant):
        xs = [r[f"{stage}_{variant}_pre_mHa_mean"] for r in abl_rows]
        xs = [x for x in xs if x == x]
        return float(np.mean(xs)) if xs else float("nan")

    print("=== ABLATION POST-opt (chem-acc metric; optimizer rescues small mols) ===")
    print(f"  PPO mean err: hetero={ag['ppo_hetero_mean_err_mHa']:.3f}  homo={ag['ppo_homo_mean_err_mHa']:.3f} mHa")
    print(f"  chem-acc rate PPO: hetero={ac['ppo_hetero_chemacc_rate']:.2f}  homo={ac['ppo_homo_chemacc_rate']:.2f}")
    print("=== ABLATION PRE-opt (structural policy quality; DISCRIMINATING) ===")
    print(f"  PPO mean pre-err: hetero={agg_pre('ppo','hetero'):.2f}  homo={agg_pre('ppo','homo'):.2f} mHa")
    print(f"  BC  mean pre-err: hetero={agg_pre('bc','hetero'):.2f}  homo={agg_pre('bc','homo'):.2f} mHa")
    print("=== Per-molecule PRE-opt (PPO) hetero vs homo ===")
    het_wins = 0
    for r in abl_rows:
        h, m = r['ppo_hetero_pre_mHa_mean'], r['ppo_homo_pre_mHa_mean']
        win = "HET" if h < m else "homo"
        het_wins += (h < m)
        print(f"  {r['molecule']:6s} pre: hetero={h:8.2f}±{r['ppo_hetero_pre_mHa_std']:6.2f}  "
              f"homo={m:8.2f}±{r['ppo_homo_pre_mHa_std']:6.2f}  -> {win}")
    print(f"  hetero wins {het_wins}/{len(abl_rows)} on PRE-opt structural error")
    if ex_rows:
        print("=== EXTRAPOLATION (PPO err mHa) ===")
        for r in ex_rows:
            print(f"  {r['molecule']:6s} hetero={r['hetero_err_mHa_mean']:8.2f}  homo={r['homo_err_mHa_mean']:8.2f}")
    print(f"\nWrote analysis to {outdir}")


if __name__ == "__main__":
    main()
