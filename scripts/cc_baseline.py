#!/usr/bin/env python3
"""Classical quantum-chemistry baselines: CCSD and CCSD(T) error to FCI, in the SAME
active space the VQE method targets. Our method reaches FCI (chemical accuracy), so the
relevant comparison is the CC error-to-FCI in that active space. Auto-detects the
coordinate unit by matching PySCF CASCI-FCI to the PennyLane qubit-Hamiltonian FCI."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
from scipy.sparse.linalg import eigsh
from pyscf import gto, scf, cc, mcscf
import mol_db

# (name, ae, ao):  weakly-correlated (4,4) + strongly-correlated chains
JOBS = [("N2",4,4),("CO",4,4),("H2O",4,4),("CH2O",4,4),("C2H4",4,4),("HF",4,4),
        ("Hchain4_str",4,4),("Hchain6_str",6,6)]

def pl_fci(name, ae, ao):
    H, nq = mol_db.build_hamiltonian(symbols=mol_db.MOL_DB[name]["symbols"],
                                     coords=mol_db.MOL_DB[name]["coords"], ae=ae, ao=ao)
    m = H.sparse_matrix(wire_order=range(nq)).tocsr()
    return float(np.real(eigsh(m, k=1, which="SA", return_eigenvectors=False, tol=1e-9, maxiter=20000)[0]))

def pyscf_run(name, ae, ao, unit):
    e = mol_db.MOL_DB[name]
    atom = [[s, tuple(map(float, c))] for s, c in zip(e["symbols"], e["coords"])]
    mol = gto.M(atom=atom, basis="sto-3g", unit=unit, verbose=0)
    mf = scf.RHF(mol).run()
    ncore = (mol.nelectron - ae) // 2
    nmo = mf.mo_coeff.shape[1]
    active = list(range(ncore, ncore + ao))
    frozen = [i for i in range(nmo) if i not in active]
    casci = mcscf.CASCI(mf, ao, ae); casci.verbose = 0
    e_fci = casci.kernel()[0]
    mycc = cc.CCSD(mf, frozen=frozen if frozen else None); mycc.verbose = 0
    mycc.kernel()
    e_ccsd = mycc.e_tot
    e_t = mycc.ccsd_t()
    return e_fci, e_ccsd, e_ccsd + e_t

rows = []
for name, ae, ao in JOBS:
    try:
        fpl = pl_fci(name, ae, ao)
        best = None
        for unit in ("Angstrom", "Bohr"):
            try:
                e_fci, e_ccsd, e_ccsdt = pyscf_run(name, ae, ao, unit)
                if best is None or abs(e_fci - fpl) < best[0]:
                    best = (abs(e_fci - fpl), unit, e_fci, e_ccsd, e_ccsdt)
            except Exception as ex:
                pass
        gap, unit, e_fci, e_ccsd, e_ccsdt = best
        row = dict(mol=name, ae=ae, ao=ao, unit=unit, fci_match_mHa=round(gap*1000,3),
                   ccsd_err_mHa=round((e_ccsd-e_fci)*1000,3),
                   ccsdt_err_mHa=round((e_ccsdt-e_fci)*1000,3))
    except Exception as ex:
        row = dict(mol=name, err=str(ex)[:100])
    rows.append(row); print(json.dumps(row), flush=True)
Path(ROOT/"outputs/phase1_20260531_085133/cc_baseline.json").write_text(json.dumps(rows, indent=2))
print("WROTE cc_baseline.json")
