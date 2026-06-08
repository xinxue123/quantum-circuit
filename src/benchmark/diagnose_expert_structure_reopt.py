#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pennylane as qml
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from benchmark.dataset_splits import canonicalize_molecule_name
from benchmark.reference_energies import get_reference_energy
from mol_db import build_hamiltonian, MOL_DB


def split_by_rank(records: List[dict]) -> Dict[int, List[dict]]:
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for rec in records:
        rank = int(rec.get("trajectory_rank", rec.get("trajectory_id", 0)))
        grouped[rank].append(rec)
    for rank in grouped:
        grouped[rank].sort(key=lambda r: int(r.get("trajectory_local_step", r.get("step", 0))))
    return dict(grouped)


def make_energy_fn(mol: str, segment: List[dict]):
    hamiltonian, n_qubits = build_hamiltonian(mol)
    ref = get_reference_energy(mol)
    hf_state = qml.qchem.hf_state(electrons=MOL_DB[mol]["ae"], orbitals=n_qubits)
    dev = qml.device("lightning.qubit", wires=n_qubits)
    gates = [
        {
            "type": str(rec.get("type", rec.get("gate_type", "DoubleExcitation"))),
            "wires": [int(x) for x in rec.get("wires", [])],
            "phi": float(rec.get("phi", 0.0)),
        }
        for rec in segment
        if rec.get("type", rec.get("gate_type", "DoubleExcitation")) != "IDENTITY"
    ]

    @qml.qnode(dev)
    def circuit(theta):
        qml.BasisState(hf_state, wires=range(n_qubits))
        for i, gate in enumerate(gates):
            if gate["type"] == "SingleExcitation":
                qml.SingleExcitation(theta[i], wires=gate["wires"][:2])
            elif gate["type"] == "DoubleExcitation":
                qml.DoubleExcitation(theta[i], wires=gate["wires"][:4])
        return qml.expval(hamiltonian)

    x0 = np.array([gate["phi"] for gate in gates], dtype=float)
    return circuit, x0, ref, n_qubits, gates


def optimize_segment(mol: str, segment: List[dict], method: str, maxiter: int) -> dict:
    energy_fn, x0, ref, n_qubits, gates = make_energy_fn(mol, segment)
    if len(x0) == 0:
        e0 = float(energy_fn(x0))
        return {
            "mol": mol,
            "n_qubits": n_qubits,
            "n_gates": 0,
            "method": method,
            "maxiter": maxiter,
            "initial_energy": e0,
            "optimized_energy": e0,
            "initial_error_mha": abs(e0 - ref) * 1000.0,
            "optimized_error_mha": abs(e0 - ref) * 1000.0,
            "success_1p6mha": abs(e0 - ref) * 1000.0 <= 1.6,
            "nit": 0,
            "success": True,
            "message": "empty circuit",
        }

    def objective(x):
        return float(energy_fn(np.asarray(x, dtype=float)))

    e0 = objective(x0)
    res = minimize(objective, x0, method=method, options={"maxiter": int(maxiter)})
    e1 = float(res.fun)
    return {
        "mol": mol,
        "n_qubits": n_qubits,
        "n_gates": len(gates),
        "method": method,
        "maxiter": maxiter,
        "initial_energy": e0,
        "optimized_energy": e1,
        "reference_energy": float(ref),
        "initial_error_mha": abs(e0 - ref) * 1000.0,
        "optimized_error_mha": abs(e1 - ref) * 1000.0,
        "success_1p6mha": abs(e1 - ref) * 1000.0 <= 1.6,
        "nit": int(getattr(res, "nit", -1)),
        "success": bool(res.success),
        "message": str(res.message),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose whether expert circuit structures can reach chemical accuracy after stronger parameter optimization.")
    parser.add_argument("--traj_dir", default=str(SRC / "data" / "trajectories_curated" / "curated_train"))
    parser.add_argument("--molecules", default="H2O,CH4,NH3,LiH,HF,C2H2,CH4O")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--method", default="BFGS", choices=["BFGS", "L-BFGS-B", "COBYLA", "Nelder-Mead"])
    parser.add_argument("--maxiter", type=int, default=200)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "expert_structure_reopt" / "diagnostics.json"))
    args = parser.parse_args()

    rows = []
    traj_dir = Path(args.traj_dir)
    for name in [x.strip() for x in args.molecules.split(",") if x.strip()]:
        mol = canonicalize_molecule_name(name)
        path = traj_dir / f"{mol}_adapt.json"
        if not path.exists():
            rows.append({"mol": mol, "error": f"missing trajectory file: {path}"})
            continue
        records = json.loads(path.read_text())
        grouped = split_by_rank(records)
        if args.rank not in grouped:
            rows.append({"mol": mol, "error": f"missing rank {args.rank}"})
            continue
        rows.append(optimize_segment(mol, grouped[args.rank], args.method, args.maxiter))
        print(json.dumps(rows[-1], sort_keys=True))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    csv_path = out.with_suffix(".csv")
    keys = sorted({k for row in rows for k in row})
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
