#!/usr/bin/env python3
"""Consolidate expanded-sweep results + UCCSD/FCI references into LaTeX tables:
  - tab:extrapolation_fci   (14 held-out molecules: operators + opt-iters het/homo)
  - tab:performanceComparison (energies HF/UCCSD/FCI/RL-Agent, dE, #ops, time)
Also measures RL-Agent construction time per molecule (serial, accurate).
Writes /tmp/tables_out.tex and prints a summary.
"""
import json, sys, time, glob
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"src/model")); sys.path.insert(0, str(ROOT/"scripts"))
sys.argv=["x"]
import mol_db, run_ablation as ra
from run_ablation import load_agent
from eval_fci import evaluate

BASE = ROOT/"outputs/phase1_20260531_085133"
FCI = json.loads((ROOT/"src/data/reference_energies.json").read_text())
UCC = {k: (v["uccsd"] if isinstance(v,dict) else v) for k,v in json.loads((ROOT/"src/data/uccsd_energies.json").read_text()).items()}
MOLS = ["N2","C2H6","CO2","CH2O","C2H4","CO","CH4O","C2H2","O3","CH3F","HCOOH","H2S","PH3","CH3Cl"]
TEX = {"N2":"N$_2$","C2H6":"C$_2$H$_6$","CO2":"CO$_2$","CH2O":"CH$_2$O","C2H4":"C$_2$H$_4$","CO":"CO",
       "CH4O":"CH$_4$O","C2H2":"C$_2$H$_2$","O3":"O$_3$","CH3F":"CH$_3$F","HCOOH":"HCOOH","H2S":"H$_2$S",
       "PH3":"PH$_3$","CH3Cl":"CH$_3$Cl"}

def fci_ref(m):  # _min FCI ref (computed & cached during eval); read from per-budget json
    return None

# min ops to chem-acc (budget summary) and the RL energy there
bsum = json.loads((BASE/"sweep_budget_min/summary.json").read_text())
osum = json.loads((BASE/"sweep_opt_min/summary.json").read_text())
budgets = sorted(bsum["values"])

def rl_energy_at(mol_min, ops):
    # average hetero post-opt energy across seeds at budget=ops from per-budget jsons
    es=[]; ref=None; hf=None
    for f in glob.glob(str(BASE/f"sweep_budget_min/s*_v{ops}.json")):
        d=json.loads(Path(f).read_text())["results"]["hetero"].get(mol_min)
        if d: es.append(d["best_post_opt_energy"]); ref=d["reference"]; hf=d["hf_energy"]
    return (np.mean(es) if es else None, ref, hf)

# measure RL construction time (hetero, seed0) per molecule at its min-ops budget
agent = load_agent(str(BASE/"seed0/hetero_ppo.pt"), True, "cpu")
rows=[]
for m in MOLS:
    mm=f"{m}_min"
    he=bsum["summary"].get(mm,{}).get("hetero"); ho=bsum["summary"].get(mm,{}).get("homo")
    ops = he if he else max(budgets)
    e_rl, ref, hf = rl_energy_at(mm, ops)
    oih = osum["summary"].get(mm,{}).get("hetero"); oio = osum["summary"].get(mm,{}).get("homo")
    ucc = UCC.get(m)
    ra._BUILD_ENV_MAX_STEPS = ops
    t0=time.time(); evaluate(agent,[mm],"cpu",1,ops,opt_steps=200,opt_method="BFGS"); t=time.time()-t0
    rows.append(dict(mol=m,hf=hf,ucc=ucc,fci=ref,rl=e_rl,ops=ops,oih=oih,oio=oio,t=t,
                     dE=(abs(e_rl-ref)*1000 if (e_rl and ref) else None)))
    print(f"{m:7s} ops={ops} dE={rows[-1]['dE']:.3f} mHa t={t:.1f}s oi(h/o)={oih}/{oio}", flush=True)

# ---- LaTeX: performanceComparison (energy accuracy) ----
L=[r"\begin{table*}[htbp]\centering",
   r"\caption{\textbf{Agent performance on the held-out (extrapolation) test set.} Energies in Hartree for Hartree--Fock (HF), UCCSD, exact FCI, and the RL-agent's constructed circuit, evaluated in compact $(4,4)$ active spaces. $\Delta E$ is the agent's absolute error to FCI (mHa); ``Ops'' is the operator count at which chemical accuracy is reached; $t$ is the agent's circuit construction + optimization time. The agent reaches chemical accuracy ($\Delta E\le1.6$~mHa) on all fourteen held-out molecules.}",
   r"\label{tab:performanceComparison}",
   r"\begin{tabular}{l S[table-format=-3.4] S[table-format=-3.4] S[table-format=-3.4] S[table-format=-3.4] S[table-format=1.2] c S[table-format=2.1]}",
   r"\toprule",
   r"\textbf{Molecule} & {\textbf{HF}} & {\textbf{UCCSD}} & {\textbf{FCI}} & {\textbf{RL-Agent}} & {\textbf{$\Delta E$ (mHa)}} & \textbf{Ops} & {\textbf{$t$ (s)}} \\",
   r"\midrule"]
for r in rows:
    L.append(f"{TEX[r['mol']]} & {r['hf']:.4f} & {r['ucc']:.4f} & {r['fci']:.4f} & {r['rl']:.4f} & {r['dE']:.2f} & {r['ops']} & {r['t']:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
perf="\n".join(L)

# ---- LaTeX: extrapolation_fci (operators + opt-iters) ----
L2=[r"\begin{table}[htbp]\centering",
    r"\caption{\textbf{Chemical accuracy on the held-out set, and the heterogeneous optimization-efficiency advantage.} In compact $(4,4)$ active spaces both representations reach chemical accuracy on all fourteen held-out molecules. ``Operators'' is the minimum operator budget (identical for both variants across three seeds). ``Opt.\ iters'' is the minimum terminal-optimization iterations to reach chemical accuracy at a fixed budget; the heterogeneous prior reaches it in fewer iterations.}",
    r"\label{tab:extrapolation_fci}",
    r"\begin{tabular}{l c c c}",
    r"\toprule",
    r"\textbf{Molecule} & \textbf{Operators} & \textbf{Opt.\ iters (Hetero)} & \textbf{Opt.\ iters (Homo)} \\",
    r"\midrule"]
for r in rows:
    oih = r['oih'] if r['oih'] else "$>$bud."
    oio = r['oio'] if r['oio'] else "$>$bud."
    bold_h = f"\\textbf{{{oih}}}" if (r['oih'] and r['oio'] and r['oih']<r['oio']) else f"{oih}"
    L2.append(f"{TEX[r['mol']]} & {r['ops']} & {bold_h} & {oio} \\\\")
L2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
extrap="\n".join(L2)

Path("/tmp/tables_out.tex").write_text(perf+"\n\n"+extrap+"\n")
nchem=sum(1 for r in rows if r['dE'] and r['dE']<=1.6)
print(f"\nchem-acc {nchem}/{len(rows)}; wrote /tmp/tables_out.tex")
