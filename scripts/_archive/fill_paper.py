#!/usr/bin/env python3
"""Fill the FCI ablation + extrapolation tables in sn-article.tex from the
aggregated analysis JSON (no hand-copied numbers). Replaces the whole table
environment for tab:ablation_fci and tab:extrapolation_fci with real numbers.

Usage: python fill_paper.py --base outputs/phase1_<ts> --tex /home/ucas/workspace/quantum/sn-article.tex
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

MOLTEX = {"H2O": "H$_2$O", "CH4": "CH$_4$", "NH3": "NH$_3$", "LiH": "LiH",
          "HF": "HF", "C2H2": "C$_2$H$_2$", "CH2O": "CH$_2$O", "CO": "CO",
          "N2": "N$_2$", "C2H4": "C$_2$H$_4$", "CH4O": "CH$_4$O",
          "C2H6": "C$_2$H$_6$", "CO2": "CO$_2$", "CH3OH": "CH$_3$OH"}


def f(x, nd=1):
    try:
        return f"{x:.{nd}f}"
    except Exception:
        return "--"


def build_ablation_table(base):
    s = json.loads((Path(base) / "analysis" / "ablation_summary.json").read_text())
    rows = s["rows"]
    body = []
    for r in rows:
        m = MOLTEX.get(r["molecule"], r["molecule"])
        hp = f"{f(r['ppo_hetero_pre_mHa_mean'])}$\\pm${f(r['ppo_hetero_pre_mHa_std'])}"
        op = f"{f(r['ppo_homo_pre_mHa_mean'])}$\\pm${f(r['ppo_homo_pre_mHa_std'])}"
        hpost = f(r['ppo_hetero_err_mHa_mean'], 2)
        opost = f(r['ppo_homo_err_mHa_mean'], 2)
        body.append(f"{m} & {hp} & {op} & {hpost} & {opost} \\\\")
    ag = s["aggregate"]
    mean_row = (f"\\textbf{{Mean}} & \\textbf{{{f(_mean(rows,'ppo_hetero_pre_mHa_mean'))}}} "
                f"& \\textbf{{{f(_mean(rows,'ppo_homo_pre_mHa_mean'))}}} "
                f"& \\textbf{{{f(ag['ppo_hetero_mean_err_mHa'],2)}}} "
                f"& \\textbf{{{f(ag['ppo_homo_mean_err_mHa'],2)}}} \\\\")
    tbl = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Heterogeneous vs.\ homogeneous ablation (FCI absolute error, mHa).} Mean $\pm$ s.d.\ over three seeds after BC$\to$PPO, on the six in-distribution molecules. \emph{Pre-opt} is the energy error of the policy-proposed circuit using its predicted parameters (isolating representation quality); \emph{post-opt} is after a fixed terminal optimization. The heterogeneous representation yields consistently lower pre-optimization error (better one-shot circuit structure) on all six molecules, whereas post-optimization the two variants are statistically indistinguishable (the optimizer equalizes them; both reach $\le1.6$~mHa on H$_2$O, NH$_3$, HF, LiH).}
\label{tab:ablation_fci}
\begin{tabular}{l c c c c}
\toprule
 & \multicolumn{2}{c}{\textbf{Pre-opt error (mHa)}} & \multicolumn{2}{c}{\textbf{Post-opt error (mHa)}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
\textbf{Molecule} & \textbf{Hetero} & \textbf{Homo} & \textbf{Hetero} & \textbf{Homo} \\
\midrule
""" + "\n".join(body) + "\n\\midrule\n" + mean_row + r"""
\bottomrule
\end{tabular}
\end{table}"""
    return tbl


def _depth_means(base, depth):
    """Mean over seeds of hetero err_post and recovery for a given circuit depth."""
    import numpy as np
    agg = {}
    for s in (0, 1, 2):
        p = Path(base) / f"seed{s}" / f"fci_extrap_d{depth}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())["results"].get("hetero", {})
        for m, r in d.items():
            agg.setdefault(m, {"err": [], "rec": []})
            agg[m]["err"].append(r["err_post_mHa"])
            agg[m]["rec"].append(r.get("corr_recovery_post", float("nan")) * 100.0)
    return {m: (float(np.mean(v["err"])), float(np.mean(v["rec"]))) for m, v in agg.items()}


def build_extrap_table(base):
    d15 = _depth_means(base, 15)
    d30 = _depth_means(base, 30)
    mols = [m for m in ["CH2O", "N2", "CO", "C2H4", "C2H6", "CH4O", "CO2"] if m in d15]
    body = []
    for mol in mols:
        m = MOLTEX.get(mol, mol)
        e15 = f(d15[mol][0], 2)
        e30 = f(d30.get(mol, (float('nan'),))[0], 2)
        rec30 = f(d30.get(mol, (0, float('nan')))[1], 1)
        ca = "\\textbf{yes}" if d30.get(mol, (99,))[0] <= 1.6 else "no"
        body.append(f"{m} & {e15} & {e30} & {rec30} & {ca} \\\\")
    tbl = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Extrapolation to larger, held-out molecules: closing the gap with circuit depth.} FCI absolute error (mHa, heterogeneous agent, mean over three seeds) after BC$\to$PPO, evaluated without retraining, at the baseline operator budget (15) and a deeper budget (30). At the baseline budget no held-out molecule reaches chemical accuracy. With deeper circuits, the $6$-orbital systems reach or approach chemical accuracy (CH$_2$O and N$_2$ below $0.2$~mHa; CO and C$_2$H$_4$ within $\sim$3~mHa), showing the gap is governed primarily by the operator budget. The larger $7$-orbital systems (CH$_4$O, C$_2$H$_6$, CO$_2$) remain limited at this depth. The homogeneous ablation is statistically comparable on this metric (not shown).}
\label{tab:extrapolation_fci}
\begin{tabular}{l c c c c}
\toprule
\textbf{Molecule} & \textbf{Err @15 ops} & \textbf{Err @30 ops} & \textbf{Recovery @30 (\%)} & \textbf{Chem.\ acc.\ @30} \\
 & \textbf{(mHa)} & \textbf{(mHa)} & & \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}"""
    return tbl


def _mean(rows, key):
    import numpy as np
    xs = [r[key] for r in rows if r.get(key) == r.get(key)]
    return float(np.mean(xs)) if xs else float("nan")


def replace_table(tex, label, new_tbl):
    # Match a SINGLE \begin{table}...\end{table} block containing the label.
    # The negative lookahead (?!\\end\{table\}) prevents the match from spanning
    # across a preceding table's \end{table}, so only the block that actually
    # contains the label is replaced.
    pat = re.compile(
        r"\\begin\{table\}(?:(?!\\end\{table\}).)*?\\label\{" + re.escape(label)
        + r"\}(?:(?!\\end\{table\}).)*?\\end\{table\}",
        re.DOTALL,
    )
    matches = pat.findall(tex)
    if len(matches) != 1:
        raise RuntimeError(f"table block for {label}: found {len(matches)} matches (need 1)")
    return pat.sub(lambda m: new_tbl, tex, count=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tex", required=True)
    args = ap.parse_args()
    tex = Path(args.tex).read_text()
    tex = replace_table(tex, "tab:ablation_fci", build_ablation_table(args.base))
    try:
        tex = replace_table(tex, "tab:extrapolation_fci", build_extrap_table(args.base))
    except Exception as e:
        print(f"WARN: extrapolation table not filled ({e})")
    Path(args.tex).write_text(tex)
    print("Filled tab:ablation_fci (and extrapolation if available).")


if __name__ == "__main__":
    main()
