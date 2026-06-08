#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pennylane as qml
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
MODEL = SRC / "model"
for p in (SRC, MODEL):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmark.dataset_splits import canonicalize_molecule_name
from benchmark.reference_energies import get_reference_energy
from mol_db import MOL_DB, build_hamiltonian


def group_records(records: List[dict]) -> Dict[int, List[dict]]:
    if any("trajectory_id" in r for r in records):
        out: Dict[int, List[dict]] = defaultdict(list)
        for r in records:
            out[int(r.get("trajectory_id", 0))].append(r)
        for tid in out:
            out[tid].sort(key=lambda r: int(r.get("trajectory_local_step", r.get("step", 0))))
        return dict(out)

    out = defaultdict(list)
    tid = 0
    prev_step = -1
    for r in records:
        step = int(r.get("step", 0))
        if out[tid] and step <= prev_step:
            tid += 1
        out[tid].append(r)
        prev_step = step
    return dict(out)


def energy_components(mol: str, segment: List[dict]):
    hamiltonian, n_qubits = build_hamiltonian(mol)
    hf_state = qml.qchem.hf_state(electrons=MOL_DB[mol]["ae"], orbitals=n_qubits)
    dev = qml.device("lightning.qubit", wires=n_qubits)
    gates = [
        {
            "type": str(r.get("type", r.get("gate_type", "DoubleExcitation"))),
            "wires": [int(x) for x in r.get("wires", [])],
            "phi": float(r.get("phi", 0.0)),
        }
        for r in segment
        if r.get("type", r.get("gate_type", "DoubleExcitation")) != "IDENTITY"
    ]

    def apply_prefix(theta, prefix_len):
        qml.BasisState(hf_state, wires=range(n_qubits))
        for i, gate in enumerate(gates[:prefix_len]):
            if gate["type"] == "SingleExcitation":
                qml.SingleExcitation(theta[i], wires=gate["wires"][:2])
            elif gate["type"] == "DoubleExcitation":
                qml.DoubleExcitation(theta[i], wires=gate["wires"][:4])

    @qml.qnode(dev)
    def final_circuit(theta):
        apply_prefix(theta, len(gates))
        return qml.expval(hamiltonian)

    prefix_qnodes = []
    for prefix_len in range(1, len(gates) + 1):
        @qml.qnode(dev)
        def prefix_circuit(theta, prefix_len=prefix_len):
            apply_prefix(theta, prefix_len)
            return qml.expval(hamiltonian)
        prefix_qnodes.append(prefix_circuit)

    return gates, final_circuit, prefix_qnodes


def reoptimize_trajectory(mol: str, tid: int, segment: List[dict], method: str, maxiter: int) -> dict:
    ref = get_reference_energy(mol)
    gates, final_circuit, prefix_qnodes = energy_components(mol, segment)
    x0 = np.array([g["phi"] for g in gates], dtype=float)
    if x0.size:
        res = minimize(lambda x: float(final_circuit(np.asarray(x, dtype=float))), x0, method=method, options={"maxiter": int(maxiter)})
        theta = np.asarray(res.x, dtype=float)
        final_energy = float(res.fun)
        success = bool(res.success)
        message = str(res.message)
        nit = int(getattr(res, "nit", -1))
    else:
        theta = x0
        final_energy = float(final_circuit(theta))
        success = True
        message = "empty"
        nit = 0

    samples = []
    prev_energy = None
    for i, gate in enumerate(gates):
        prefix_energy = float(prefix_qnodes[i](theta[: i + 1]))
        delta = 0.0 if prev_energy is None else float(prev_energy - prefix_energy)
        rec = {
            "curation_source": "offline_adapt_vqe_bfgs_reoptimized",
            "source": "offline_adapt_vqe",
            "uses_ppo_rollouts": False,
            "mol": mol,
            "trajectory_id": int(tid),
            "trajectory_local_step": int(i),
            "step": int(i),
            "type": gate["type"],
            "wires": gate["wires"],
            "phi": float(theta[i]),
            "energy": prefix_energy,
            "delta_E": delta,
            "decision": [(tuple(gate["wires"]), 1.0, -delta)],
            "reference_energy": float(ref),
            "final_energy_reoptimized": final_energy,
            "final_error_mha": abs(final_energy - ref) * 1000.0,
        }
        samples.append(rec)
        prev_energy = prefix_energy
    return {
        "mol": mol,
        "trajectory_id": int(tid),
        "n_steps": len(samples),
        "final_energy": final_energy,
        "reference_energy": float(ref),
        "final_error_mha": abs(final_energy - ref) * 1000.0,
        "success_1p6mha": abs(final_energy - ref) * 1000.0 <= 1.6,
        "optimizer_method": method,
        "optimizer_maxiter": int(maxiter),
        "optimizer_nit": nit,
        "optimizer_success": success,
        "optimizer_message": message,
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a stronger offline expert dataset by BFGS-reoptimizing ADAPT structures and selecting the best trajectories.")
    ap.add_argument("--input_dirs", required=True, help="Comma-separated trajectory directories")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--molecules", required=True)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--method", default="BFGS", choices=["BFGS", "L-BFGS-B", "COBYLA", "Nelder-Mead"])
    ap.add_argument("--maxiter", type=int, default=160)
    ap.add_argument("--max_trajs_per_mol", type=int, default=20)
    args = ap.parse_args()

    input_dirs = [Path(x) for x in args.input_dirs.split(",") if x.strip()]
    mols = [canonicalize_molecule_name(x.strip()) for x in args.molecules.split(",") if x.strip()]
    out = Path(args.output_dir)
    meta_dir = out / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for mol in mols:
        candidates = []
        for input_dir in input_dirs:
            f = input_dir / f"{mol}_adapt.json"
            if not f.exists():
                continue
            records = json.loads(f.read_text())
            groups = group_records(records)
            for tid, segment in list(groups.items())[: args.max_trajs_per_mol]:
                if not segment:
                    continue
                print(f"[reopt] {mol} {input_dir.name} tid={tid} steps={len(segment)}", flush=True)
                item = reoptimize_trajectory(mol, tid, segment, args.method, args.maxiter)
                item["input_dir"] = str(input_dir)
                candidates.append(item)
        candidates.sort(key=lambda x: (x["final_error_mha"], -x["n_steps"]))
        selected = candidates[: args.top_k]
        flat = []
        for rank, cand in enumerate(selected):
            for rec in cand["samples"]:
                rec = dict(rec)
                rec["trajectory_rank"] = rank
                rec["original_input_dir"] = cand.get("input_dir")
                flat.append(rec)
        (out / f"{mol}_adapt.json").write_text(json.dumps(flat, indent=2) + "\n")
        if selected:
            best = selected[0]
            print(f"[best] {mol} error={best['final_error_mha']:.3f} mHa success={best['success_1p6mha']} steps={best['n_steps']}", flush=True)
        else:
            print(f"[missing] {mol}", flush=True)
        for rank, cand in enumerate(selected):
            summary.append({k: v for k, v in cand.items() if k != "samples"} | {"trajectory_rank": rank})

    (meta_dir / "summary.json").write_text(json.dumps({"uses_ppo_rollouts": False, "source": "offline_adapt_vqe", "rows": summary}, indent=2) + "\n")
    keys = sorted({k for r in summary for k in r})
    with (meta_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(summary)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
