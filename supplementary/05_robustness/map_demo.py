#!/usr/bin/env python3
"""Mapping robustness: run the coupling-readout (graph) construction under
Jordan-Wigner, Bravyi-Kitaev, and parity fermion-to-qubit mappings. The selection
signal is the fermionic Hamiltonian coupling (mapping-independent); we verify that the
FCI energy and the chemical-accuracy outcome are identical across mappings. Dense
8-qubit algebra: mapped H, mapped HF reference (product of mapped creation operators on
vacuum), and exp(theta * mapped generator) gates."""
import sys, json, itertools
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from pennylane.fermi import FermiC, FermiA
from scipy.optimize import minimize
from scipy.linalg import expm
import mol_db, gym_env_adapt as ge
CHEM = 1.6
GENFN = {"jordan_wigner": qml.jordan_wigner, "bravyi_kitaev": qml.bravyi_kitaev, "parity": qml.parity_transform}

def dense(op, nq):
    return np.array(qml.matrix(op, wire_order=range(nq)), dtype=complex)

def map_gen(fw, nq, mapping):
    fn = GENFN[mapping]
    try:
        return fn(fw, nq)
    except TypeError:
        return fn(fw)

# coupling-ranked doubles (mapping-independent) + mapped generators
def coupling_order(Hj, ae, nq):
    occ, vir = ge.hf_occ_virt_sets(ae, nq)
    bk = ge.collect_double_candidates_with_coeff(Hj, occ, vir)
    coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
    _, doubles = qml.qchem.excitations(ae, nq)
    dl = [tuple(w) for w in doubles]
    dl.sort(key=lambda w: -coup.get(w, coup.get(tuple(sorted(w)), 0.0)))
    return dl

def creation_matrix(i, nq, mapping):
    return dense(map_gen(FermiC(i), nq, mapping), nq)

def double_generator(w, nq, mapping):
    i, j, a, b = w  # excitations() returns [i,j,a,b]
    T = FermiC(a) * FermiC(b) * FermiA(j) * FermiA(i)
    Td = FermiC(i) * FermiC(j) * FermiA(b) * FermiA(a)
    return dense(map_gen(T - Td, nq, mapping), nq)

def run2(mol, mapping, max_ops=14):
    e = mol_db.MOL_DB[mol]; ae, ao = e["ae"], e["ao"]
    Hj, nq = mol_db.build_hamiltonian(mol)
    Hm_op, _ = qml.qchem.molecular_hamiltonian(e["symbols"], np.array(e["coords"], float),
                  active_electrons=ae, active_orbitals=ao, basis="sto-3g", method="pyscf", mapping=mapping)
    Hm = dense(Hm_op, nq)
    fci = float(np.min(np.linalg.eigvalsh(Hm)).real)
    hf = qml.qchem.hf_state(ae, nq); occ_so = [i for i in range(nq) if hf[i] == 1]
    psi0 = np.zeros(2 ** nq, complex); psi0[0] = 1.0
    for i in occ_so:
        psi0 = creation_matrix(i, nq, mapping) @ psi0
    psi0 = psi0 / np.linalg.norm(psi0)
    order = coupling_order(Hj, ae, nq)
    sel_gens = []
    def energy(theta):
        psi = psi0.copy()
        for th, G in zip(theta, sel_gens):
            psi = expm(th * G) @ psi
        return float(np.real(np.vdot(psi, Hm @ psi)))
    theta = []
    for w in order[:max_ops]:
        sel_gens.append(double_generator(w, nq, mapping))
        r = minimize(lambda x: energy(x), np.array(list(theta) + [0.0]), method="COBYLA",
                     options={"maxiter": 400, "tol": 1e-8})
        theta = list(r.x); E = float(r.fun); err = abs(E - fci) * 1000
        if err <= CHEM:
            return dict(mol=mol, mapping=mapping, nq=nq, fci=round(fci, 6), n_ops=len(sel_gens),
                        err_mHa=round(err, 4), chem=True)
    return dict(mol=mol, mapping=mapping, nq=nq, fci=round(fci, 6), n_ops=len(sel_gens),
                err_mHa=round(err, 4), chem=False)

rows = []
for mol in ["H2O", "LiH", "NH3"]:
    for mp in ["jordan_wigner", "bravyi_kitaev", "parity"]:
        try:
            r = run2(mol, mp)
        except Exception as ex:
            r = dict(mol=mol, mapping=mp, err=str(ex)[:90])
        rows.append(r); print(json.dumps(r), flush=True)
Path(ROOT / "outputs/phase1_20260531_085133/map_demo.json").write_text(json.dumps(rows, indent=2))
print("WROTE map_demo.json")
