#!/usr/bin/env python3
"""Compute UCCSD reference energies (the achievable singles+doubles target) for
each molecule, to serve as the 'chemical accuracy' reference (matching the
manuscript's UCCSD benchmark). Caches to src/data/uccsd_energies.json.

UCCSD energy = full singles+doubles ansatz on the HF state, variationally
optimized (adjoint gradients). This is the best the agent's operator family can
reach; agent error vs this measures how much of UCCSD the policy captures.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "model"))

import pennylane as qml
from pennylane import numpy as pnp
import mol_db

CACHE = ROOT / "src" / "data" / "uccsd_energies.json"
MOLS = ["H2O", "CH4", "NH3", "LiH", "HF", "C2H2", "CH2O", "CO", "N2",
        "C2H4", "CH4O", "C2H6", "CO2"]


def uccsd_energy(mol, maxiter=200, tol=1e-7):
    H, nq = mol_db.build_hamiltonian(mol)
    e = mol_db.MOL_DB[mol]
    ae = e["ae"]
    singles, doubles = qml.qchem.excitations(ae, nq)
    s_wires, d_wires = qml.qchem.excitations_to_wires(singles, doubles)
    hf = qml.qchem.hf_state(ae, nq)
    dev = qml.device("lightning.qubit", wires=nq)

    @qml.qnode(dev, diff_method="adjoint")
    def cost(params):
        qml.UCCSD(params, wires=range(nq), s_wires=s_wires, d_wires=d_wires, init_state=hf)
        return qml.expval(H)

    n_params = len(singles) + len(doubles)
    params = pnp.zeros(n_params, requires_grad=True)
    opt = qml.AdamOptimizer(stepsize=0.1)
    prev = None
    for it in range(maxiter):
        params, energy = opt.step_and_cost(cost, params)
        if prev is not None and abs(energy - prev) < tol:
            break
        prev = energy
    return float(cost(params)), n_params


def main():
    cache = {}
    if CACHE.exists():
        cache = json.loads(CACHE.read_text())
    for mol in MOLS:
        if mol in cache:
            print(f"{mol}: cached {cache[mol]['uccsd']:.6f}", flush=True)
            continue
        t0 = time.time()
        try:
            e, npar = uccsd_energy(mol)
            cache[mol] = {"uccsd": e, "n_params": npar}
            CACHE.write_text(json.dumps(cache, indent=2, sort_keys=True))
            print(f"{mol}: UCCSD={e:.6f} ({npar} params, {time.time()-t0:.0f}s)", flush=True)
        except Exception as ex:
            print(f"{mol}: FAILED {ex}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
