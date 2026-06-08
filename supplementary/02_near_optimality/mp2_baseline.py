#!/usr/bin/env python3
"""MP2-weighted operator ranking as an additional baseline against the training-free
coupling readout. For each double excitation i,j -> a,b the coupling readout ranks by
the bare two-electron coupling magnitude |h| (= the ADAPT first-order gradient at HF,
the MP2 *numerator*). The MP2 baselines additionally divide by the orbital-energy
denominator Delta = (eps_a+eps_b-eps_i-eps_j):
   mp2_amp    : |h| / |Delta|        (first-order MP2 amplitude)
   mp2_energy : |h|^2 / |Delta|      (second-order MP2 pair-energy contribution)
Identical incremental ADAPT-style construction (adapt_compare.run, mode='policy')
and identical operator pool are used for every ranking, so only the *ordering* differs.
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("scripts", "src", "src/model"):
    sys.path.insert(0, str(ROOT / p))
import adapt_compare as ac
import mol_db
import gym_env_adapt as ge
from pyscf import gto, scf

def eps_spinorbital(mol, nq):
    e = mol_db.MOL_DB[mol]
    atom = [[s, tuple(float(x) for x in c)] for s, c in zip(e["symbols"], e["coords"])]
    m = gto.M(atom=atom, basis="sto-3g", unit="Angstrom", verbose=0)
    mf = scf.RHF(m); mf.kernel()
    ncore = (m.nelectron - e["ae"]) // 2
    eps = np.asarray(mf.mo_energy)[ncore:ncore + e["ao"]]   # active spatial-orbital energies
    return np.repeat(eps, 2)                                # spin-orbital k -> spatial k//2

def mp2_order(mol, weight):
    H, nq, fci, hf, pool, energy = ac.setup(mol)
    ae = mol_db.MOL_DB[mol]["ae"]
    occ, vir = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(H, occ, vir)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    eps = eps_spinorbital(mol, nq)
    sc = []
    for (t, w) in pool:
        if t != "D":
            sc.append(-1e18); continue
        num = coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
        occw = [x for x in w if x < ae]; virw = [x for x in w if x >= ae]
        denom = sum(eps[a] for a in virw) - sum(eps[i] for i in occw)
        d = abs(denom) if abs(denom) > 1e-9 else 1e-9
        sc.append(num / d if weight == "amp" else (num * num) / d)
    return list(np.argsort(sc)[::-1])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mols", required=True)
    ap.add_argument("--max_ops", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mols = a.mols.split(",")
    res = []
    for mol in mols:
        for weight in ("amp", "energy"):
            t0 = time.time()
            order = mp2_order(mol, weight)
            r = ac.run(mol, "policy", policy_order=order, max_ops=a.max_ops)
            r["mode"] = "mp2_" + weight; r["t"] = time.time() - t0
            res.append(r)
            print(f"{mol:20s} mp2_{weight:6s} ops={r['n_ops']:3d} err={r['err_mHa']:7.3f} "
                  f"chem={r['chem']} ({r['t']:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    ng = sum(1 for r in res if r["mode"] == "mp2_amp" and r["chem"])
    ne = sum(1 for r in res if r["mode"] == "mp2_energy" and r["chem"])
    na = sum(1 for r in res if r["mode"] == "mp2_amp")
    print(f"\nSUMMARY  mp2_amp {ng}/{na} chem-acc | mp2_energy {ne}/{na} chem-acc")
    print("wrote", a.out)
