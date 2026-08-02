#!/usr/bin/env python3
"""
Deterministic ADAPT trajectory generator (doubles-only).

Key properties
--------------
1. Forces PySCF/BLAS to one thread before importing NumPy/PennyLane.
2. Uses deterministic tie-breaking by the smallest pool index.
3. Saves every step's signed candidate gradients, selected gradient, energy,
   optimized parameters, and tie set.
4. Saves software/data/Hamiltonian fingerprints for auditability.
5. Writes atomically after every completed molecule and supports resume.

Examples
--------
Single molecule test:
    python gen_traj2_deterministic.py qm9_gdb_23_66 traj_66_regen_test.json 60 --overwrite

All registered (6,6) active-space molecules:
    python gen_traj2_deterministic.py ALL66 traj_66_regen_v2.json 60 --expect-count 129
"""

import os

for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/work/home/lihao/workspace/quantum-circuit").resolve()
OUT_DIR = ROOT / "outputs" / "phase1_20260531_085133"
QM9_DATA = ROOT / "data" / "qm9" / "qm9_sample.json"

for _relative in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / _relative))

import pennylane as qml
from pennylane import numpy as pnp
import pyscf

pyscf.lib.num_threads(1)

import adapt_compare as A
import gym_env_adapt as ge
import mol_db

GENERATOR_VERSION = "deterministic_adapt_traj_v2"
DEFAULT_SEED = 0


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def hamiltonian_sha256(H: Any) -> str:
    coefficients, operators = H.terms()
    entries = []

    for coefficient, operator in zip(coefficients, operators):
        value = complex(np.asarray(coefficient).item())
        entries.append(
            {
                "operator": str(operator),
                "real": float(value.real),
                "imag": float(value.imag),
            }
        )

    entries.sort(key=lambda item: (item["operator"], item["real"], item["imag"]))
    encoded = json.dumps(
        entries,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        handle.flush()
        os.fsync(handle.fileno())

    temporary.replace(path)


def normalize_wires(wires: Any) -> tuple[int, ...]:
    return tuple(int(value) for value in wires)


def features(H: Any, nq: int, ae: int, pool: list[Any]):
    occupied, virtual = ge.hf_occ_virt_sets(ae, nq)
    bookkeeping = ge.collect_double_candidates_with_coeff(
        H,
        occupied,
        virtual,
    )

    coupling = {
        normalize_wires(item["wires"]): float(item.get("coeff_sum", 0.0))
        for item in bookkeeping.values()
    }

    h_stats = ge.h_stats_and_adjacency_from_H(H, nq)
    z_weight = np.asarray(h_stats[0], dtype=float)
    coupling_weight = np.asarray(h_stats[1], dtype=float)

    double_indices = [
        index
        for index, (operator_type, _) in enumerate(pool)
        if operator_type == "D"
    ]

    pool_features: dict[int, list[float]] = {}
    pool_metadata: dict[int, dict[str, Any]] = {}

    for index in double_indices:
        operator_type, wires_raw = pool[index]
        wires = normalize_wires(wires_raw)

        coefficient_sum = coupling.get(
            wires,
            coupling.get(tuple(sorted(wires)), 0.0),
        )

        pool_features[index] = (
            [float(coefficient_sum)]
            + [float(z_weight[wire]) for wire in wires]
            + [float(coupling_weight[wire]) for wire in wires]
        )

        pool_metadata[index] = {
            "type": str(operator_type),
            "wires": list(wires),
        }

    return double_indices, pool_features, pool_metadata


def candidate_gradients(
    energy: Any,
    pool: list[Any],
    selected: list[int],
    theta: list[float],
    remaining: list[int],
) -> dict[int, float]:
    base_operators = [pool[index] for index in selected]
    gradients: dict[int, float] = {}

    for index in remaining:
        parameters = pnp.array(
            list(theta) + [0.0],
            requires_grad=True,
        )

        gradient_vector = qml.grad(energy)(
            parameters,
            base_operators + [pool[index]],
        )

        gradients[index] = float(
            np.asarray(gradient_vector, dtype=float)[-1]
        )

    return gradients


def select_best(
    gradients: dict[int, float],
    tie_atol: float,
) -> tuple[int, float, list[int]]:
    maximum = max(abs(value) for value in gradients.values())

    ties = sorted(
        index
        for index, value in gradients.items()
        if np.isclose(
            abs(value),
            maximum,
            rtol=0.0,
            atol=tie_atol,
        )
    )

    best = ties[0]
    return best, maximum, ties


def generate_one(
    key: str,
    max_ops: int,
    tie_atol: float,
    seed: int,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)

    H, nq, fci, hf, pool, energy = A.setup(key)

    molecule_entry = mol_db.MOL_DB[key]
    ae = int(molecule_entry["ae"])
    ao = int(molecule_entry.get("ao", nq // 2))

    double_indices, pool_features, pool_metadata = features(
        H,
        nq,
        ae,
        pool,
    )

    selected: list[int] = []
    theta: list[float] = []
    sequence: list[dict[str, Any]] = []

    initial_hamiltonian_hash = hamiltonian_sha256(H)

    for step_index in range(max_ops):
        remaining = [
            index
            for index in double_indices
            if index not in selected
        ]

        if not remaining:
            break

        gradients = candidate_gradients(
            energy=energy,
            pool=pool,
            selected=selected,
            theta=theta,
            remaining=remaining,
        )

        best, maximum_abs_gradient, ties = select_best(
            gradients,
            tie_atol=tie_atol,
        )

        selected.append(best)

        theta, energy_value, function_calls = A.opt(
            energy,
            [pool[index] for index in selected],
            list(theta) + [0.0],
        )

        theta = [float(value) for value in np.asarray(theta, dtype=float)]
        energy_value = float(energy_value)
        energy_error_mha = abs(energy_value - float(fci)) * 1000.0

        sequence.append(
            {
                "step": int(step_index),
                "idx": int(best),
                "wires": pool_metadata[best]["wires"],
                "selected_gradient": float(gradients[best]),
                "maximum_abs_gradient": float(maximum_abs_gradient),
                "tie_indices": [int(index) for index in ties],
                "candidate_gradients": {
                    str(index): float(gradients[index])
                    for index in sorted(gradients)
                },
                "theta": theta,
                "energy_eh": energy_value,
                "energy_error_mha": float(energy_error_mha),
                "optimizer_function_calls": int(function_calls),
            }
        )

        print(
            f"{key}: step={step_index + 1:02d} "
            f"idx={best:3d} "
            f"|g|={maximum_abs_gradient:.12e} "
            f"E={energy_value:.12f} "
            f"err={energy_error_mha:.6f} mHa",
            flush=True,
        )

        if energy_error_mha <= 1.6:
            break

    return {
        "mol": key,
        "nq": int(nq),
        "ae": ae,
        "ao": ao,
        "fci_energy_eh": float(fci),
        "hf_state": [int(value) for value in np.asarray(hf, dtype=int)],
        "hamiltonian_sha256": initial_hamiltonian_hash,
        "poolfeat": {
            str(index): values
            for index, values in sorted(pool_features.items())
        },
        "poolmeta": {
            str(index): metadata
            for index, metadata in sorted(pool_metadata.items())
        },
        "seq": sequence,
        "_meta": {
            "generator_version": GENERATOR_VERSION,
            "deterministic_single_thread": True,
            "seed": int(seed),
            "tie_atol": float(tie_atol),
            "root": str(ROOT),
            "qm9_data": str(QM9_DATA),
            "qm9_data_sha256": sha256_file(QM9_DATA),
            "git_commit": git_commit(ROOT),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pennylane": qml.__version__,
            "pyscf": pyscf.__version__,
            "pyscf_threads": int(pyscf.lib.num_threads()),
            "thread_environment": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "BLIS_NUM_THREADS",
                    "PYTHONHASHSEED",
                )
            },
            "generated_at_unix": time.time(),
        },
    }


def parse_keys(argument: str) -> list[str]:
    if argument.strip().upper() == "ALL66":
        keys = sorted(
            key
            for key, entry in mol_db.MOL_DB.items()
            if key.endswith("_66")
            and int(entry.get("ae", -1)) == 6
            and int(entry.get("ao", -1)) == 6
        )
    else:
        keys = [
            key.strip()
            for key in argument.split(",")
            if key.strip()
        ]

    missing = [
        key
        for key in keys
        if key not in mol_db.MOL_DB
    ]

    if missing:
        raise KeyError(f"Unknown molecule keys: {missing}")

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate molecule keys were supplied.")

    return keys


def load_compatible_existing(
    output_path: Path,
    overwrite: bool,
) -> dict[str, dict[str, Any]]:
    if overwrite or not output_path.is_file():
        return {}

    try:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Cannot resume from invalid JSON file: {output_path}"
        ) from exc

    if not isinstance(payload, list):
        raise TypeError(
            f"Expected a top-level list in {output_path}"
        )

    compatible = {}

    for record in payload:
        if not isinstance(record, dict):
            continue

        metadata = record.get("_meta", {})

        if (
            record.get("mol")
            and metadata.get("generator_version") == GENERATOR_VERSION
            and metadata.get("deterministic_single_thread") is True
        ):
            compatible[str(record["mol"])] = record

    return compatible


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministic doubles-only ADAPT trajectory generator."
    )
    parser.add_argument(
        "keys",
        help="Comma-separated MOL_DB keys, or ALL66.",
    )
    parser.add_argument(
        "out_file",
        help=(
            "Output JSON file. Relative paths are written under "
            f"{OUT_DIR}."
        ),
    )
    parser.add_argument(
        "max_ops",
        nargs="?",
        type=int,
        default=60,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Discard a compatible partial output instead of resuming.",
    )
    parser.add_argument(
        "--expect-count",
        type=int,
        default=None,
        help="Fail before computation unless the resolved key count matches.",
    )
    parser.add_argument(
        "--tie-atol",
        type=float,
        default=1e-12,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    args = parser.parse_args()

    if args.max_ops <= 0:
        parser.error("max_ops must be positive.")

    if args.tie_atol < 0:
        parser.error("--tie-atol must be nonnegative.")

    keys = parse_keys(args.keys)

    if args.expect_count is not None and len(keys) != args.expect_count:
        raise RuntimeError(
            f"Resolved {len(keys)} keys, expected {args.expect_count}."
        )

    output_path = Path(args.out_file)
    if not output_path.is_absolute():
        output_path = OUT_DIR / output_path
    output_path = output_path.resolve()

    failure_path = output_path.with_suffix(
        output_path.suffix + ".failures.json"
    )

    records_by_key = load_compatible_existing(
        output_path=output_path,
        overwrite=args.overwrite,
    )

    print("=" * 78)
    print("Generator version:", GENERATOR_VERSION)
    print("Output:", output_path)
    print("Requested molecules:", len(keys))
    print("Compatible completed molecules:", len(records_by_key))
    print("PySCF threads:", pyscf.lib.num_threads())
    print("PennyLane:", qml.__version__)
    print("PySCF:", pyscf.__version__)
    print("NumPy:", np.__version__)
    print("QM9 SHA256:", sha256_file(QM9_DATA))
    print("=" * 78, flush=True)

    failures: list[dict[str, Any]] = []

    for ordinal, key in enumerate(keys, start=1):
        if key in records_by_key:
            print(
                f"[{ordinal}/{len(keys)}] {key}: already complete, skipping",
                flush=True,
            )
            continue

        started = time.time()

        try:
            print(
                f"[{ordinal}/{len(keys)}] {key}: starting",
                flush=True,
            )

            record = generate_one(
                key=key,
                max_ops=args.max_ops,
                tie_atol=args.tie_atol,
                seed=args.seed,
            )

            records_by_key[key] = record

            ordered_payload = [
                records_by_key[item]
                for item in keys
                if item in records_by_key
            ]

            atomic_write_json(
                output_path,
                ordered_payload,
            )

            print(
                f"[{ordinal}/{len(keys)}] {key}: "
                f"complete, steps={len(record['seq'])}, "
                f"elapsed={time.time() - started:.1f}s, "
                f"checkpoint={output_path}",
                flush=True,
            )

        except Exception as exc:
            failure = {
                "mol": key,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            atomic_write_json(failure_path, failures)

            print(
                f"[{ordinal}/{len(keys)}] {key}: ERROR {exc!r}",
                flush=True,
            )
            traceback.print_exc()

    completed = [
        records_by_key[key]
        for key in keys
        if key in records_by_key
    ]

    atomic_write_json(output_path, completed)

    total_steps = sum(
        len(record.get("seq", []))
        for record in completed
    )

    print("=" * 78)
    print(
        f"WROTE {output_path} "
        f"({len(completed)} molecules, {total_steps} steps)"
    )

    if failures:
        print(
            f"FAILURES {failure_path} ({len(failures)} molecules)"
        )
        raise SystemExit(1)

    if failure_path.exists():
        failure_path.unlink()

    print("STATUS: SUCCESS")
    print("=" * 78)


if __name__ == "__main__":
    main()
