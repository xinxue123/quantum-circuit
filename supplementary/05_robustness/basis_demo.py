#!/usr/bin/env python3
"""Beyond STO-3G: run the training-free coupling (graph) readout in the cc-pVDZ basis.
Reuses the validated adapt_compare engine by overriding the basis for a registered
molecule (Jordan-Wigner). FCI reference via eigsh on the same Hamiltonian.
Usage: python basis_demo.py <MOL> <ae> <ao> <basis>"""
import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import pennylane as qml
import mol_db

MOL = sys.argv[1]; AE = int(sys.argv[2]); AO = int(sys.argv[3]); BASIS = sys.argv[4] if len(sys.argv) > 4 else "cc-pvdz"
base = mol_db.MOL_DB[MOL]
key = f"{MOL}_{BASIS}_{AE}{AO}".replace("-", "")
mol_db.MOL_DB[key] = {"symbols": base["symbols"], "coords": base["coords"], "ae": AE, "ao": AO}

_ORIG = mol_db.build_hamiltonian
def _patched(name=None, symbols=None, coords=None, ae=None, ao=None):
    if name == key:
        e = mol_db.MOL_DB[key]
        return qml.qchem.molecular_hamiltonian(e["symbols"], np.array(e["coords"], float),
                    active_electrons=AE, active_orbitals=AO, basis=BASIS, method="pyscf")
    return _ORIG(name=name, symbols=symbols, coords=coords, ae=ae, ao=ao)
mol_db.build_hamiltonian = _patched

import adapt_compare as A
t0 = time.time()
r = A.run(key, "graph", max_ops=60)
r["wall_s"] = round(time.time() - t0, 1); r["mol"] = MOL; r["basis"] = BASIS; r["active"] = f"({AE},{AO})"
print(json.dumps(r), flush=True)
Path(ROOT / f"outputs/phase1_20260531_085133/basis_{MOL}_{BASIS}_{AE}{AO}.json".replace("-", "")).write_text(json.dumps(r))
