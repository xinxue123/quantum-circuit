#!/usr/bin/env python3
"""Larger active-space experiment: (10,10) = 20 qubits.
Reuses the validated adapt_compare engine (graph coupling readout / random) and the
qubit-Hamiltonian FCI reference (eigsh). At (10,10) the gradient criterion would have
to screen a ~2000-operator pool every step (prohibitive), so we report the training-free
graph readout vs random. One molecule per process for parallelism.

Usage: python bigcas_demo.py <MOL> <mode> <max_ops>
"""
import sys, json, time
from pathlib import Path
ROOT = Path("/home/ucas/workspace/QC_base_graph")
for p in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / p))
import mol_db

MOL = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "graph"
MAXOPS = int(sys.argv[3]) if len(sys.argv) > 3 else 60

# register a (10,10) variant of the requested molecule
base = mol_db.MOL_DB[MOL]
key = f"{MOL}_t1010"
mol_db.MOL_DB[key] = {"symbols": base["symbols"], "coords": base["coords"], "ae": 10, "ao": 10}

import adapt_compare as A
t0 = time.time()
r = A.run(key, MODE, max_ops=MAXOPS)
r["wall_s"] = round(time.time() - t0, 1)
r["mol"] = MOL
print(json.dumps(r), flush=True)
Path(ROOT / f"outputs/phase1_20260531_085133/bigcas_{MOL}_{MODE}.json").write_text(json.dumps(r))
