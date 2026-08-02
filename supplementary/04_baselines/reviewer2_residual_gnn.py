#!/usr/bin/env python3
"""
Reviewer-2 residual HeteroGNN experiment (protocol 8).

This script converts the validated protocol-7 step cache into one heterogeneous
graph per ADAPT step, then trains an edge-level residual GNN.

Graph schema
------------
orb --member_occ--> occ_pair
orb --member_virt-> virt_pair
orb --couple------> orb
occ_pair --candidate--> virt_pair

The candidate relation is the double-excitation pool.  The GNN predicts a
bounded residual correction for every remaining candidate edge:

    score_e = coupling_e + alpha * tanh(residual_e)

The final layer is zero-initialized, so epoch -1 is exactly the fixed coupling
baseline.  Checkpoint selection uses validation micro-MRR and may retain epoch
-1 if training does not improve it.

Input
-----
The script reads:
    reviewer2_residual_26d_stepnorm_cache.pkl

That cache already contains deterministic, stored-gradient labels and
per-step-normalized coupling baselines.  No Hamiltonian is regenerated.

Outputs
-------
<outdir>/
    graph_cache_protocol8.pkl
    residual_gnn_results.json
    residual_gnn_summary.csv
    models/<stage>_seed<seed>.pt
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

# Keep numerical libraries single-threaded unless the scheduler explicitly
# provides a larger allocation.
for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import pennylane as qml
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PennyLane is required to reconstruct excitation wires") from exc

try:
    from scipy.stats import rankdata, spearmanr
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("SciPy is required for ranking metrics") from exc

try:
    from torch_geometric.data import Batch, HeteroData
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import GATv2Conv, HeteroConv, Linear, global_mean_pool
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "torch-geometric is required. Use the same environment as the existing "
        "heterogeneous-graph Agent."
    ) from exc


PROTOCOL_VERSION = 8
SPLIT_SEED = 20260730
DEFAULT_ROOT = Path("/work/home/lihao/workspace/quantum-circuit")
DEFAULT_SOURCE_CACHE = (
    DEFAULT_ROOT
    / "outputs/phase1_20260531_085133"
    / "reviewer2_residual_26d_stepnorm_cache.pkl"
)
DEFAULT_OUTDIR = (
    DEFAULT_ROOT
    / "outputs/phase1_20260531_085133"
    / "reviewer2_residual_gnn"
)

FEATURE_NAMES = (
    "coupling",
    "occ_i",
    "occ_j",
    "occ_a",
    "occ_b",
    "occupation_availability",
    "abs_1rdm_i_a",
    "abs_1rdm_i_b",
    "abs_1rdm_j_a",
    "abs_1rdm_j_b",
    "pair_density_i_j",
    "pair_density_a_b",
    "pair_density_i_a",
    "pair_density_i_b",
    "pair_density_j_a",
    "pair_density_j_b",
    "abs_2rdm_pair_transfer",
    "real_2rdm_pair_transfer",
    "mean_abs_3rdm_conditional_transfer",
    "max_abs_3rdm_conditional_transfer",
    "std_abs_3rdm_conditional_transfer",
    "sum_abs_3rdm_conditional_transfer",
    "selected_occupied_overlap",
    "selected_virtual_overlap",
    "selected_any_orbital_overlap",
    "selected_pool_fraction",
)

# Candidate feature masks and node-state masks.
# orb node columns:
#   0 HF occupation
#   1 current occupation
#   2 occupation change
#   3 selected occupied-pair incidence
#   4 selected virtual-pair incidence
#   5 normalized orbital index
STAGES = {
    "static_graph": {
        "candidate_columns": (0,),
        "orb_columns": (0, 5),
        "pair_columns": (0, 1),
        "use_orb_state_edges": False,
    },
    "state_2rdm": {
        "candidate_columns": tuple(range(18)),
        "orb_columns": (0, 1, 2, 5),
        "pair_columns": tuple(range(8)),
        "use_orb_state_edges": True,
    },
    "state_3rdm": {
        "candidate_columns": tuple(range(22)),
        "orb_columns": (0, 1, 2, 5),
        "pair_columns": tuple(range(8)),
        "use_orb_state_edges": True,
    },
    "full_context": {
        "candidate_columns": tuple(range(26)),
        "orb_columns": tuple(range(6)),
        "pair_columns": tuple(range(9)),
        "use_orb_state_edges": True,
    },
}

RANK_METRICS = (
    "top1",
    "top3",
    "top5",
    "top10",
    "mrr",
    "mean_rank",
    "median_rank",
    "mean_spearman",
    "mean_ndcg5",
    "mean_ndcg10",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def first_present(mapping: dict[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in mapping:
            return mapping[name]
    raise KeyError(f"None of the required keys are present: {names}")


@dataclass(frozen=True)
class PoolDefinition:
    n_qubits: int
    active_electrons: int
    hf: np.ndarray
    pool: tuple[tuple[str, tuple[int, ...]], ...]
    double_indices: tuple[int, ...]
    candidate_info: dict[int, tuple[tuple[int, int], tuple[int, int], tuple[int, ...]]]
    occupied_pairs: tuple[tuple[int, int], ...]
    virtual_pairs: tuple[tuple[int, int], ...]


def make_pool(n_qubits: int = 12, active_electrons: int = 6) -> PoolDefinition:
    hf = np.asarray(
        qml.qchem.hf_state(active_electrons, n_qubits),
        dtype=np.int64,
    )
    singles, doubles = qml.qchem.excitations(active_electrons, n_qubits)
    pool: list[tuple[str, tuple[int, ...]]] = [
        ("S", tuple(map(int, wires))) for wires in singles
    ]
    pool.extend(("D", tuple(map(int, wires))) for wires in doubles)

    occupied = {index for index, value in enumerate(hf) if int(value) == 1}
    virtual = set(range(n_qubits)) - occupied

    candidate_info: dict[
        int, tuple[tuple[int, int], tuple[int, int], tuple[int, ...]]
    ] = {}
    double_indices: list[int] = []
    for index, (kind, wires) in enumerate(pool):
        if kind != "D":
            continue
        occupied_wires = tuple(sorted(w for w in wires if w in occupied))
        virtual_wires = tuple(sorted(w for w in wires if w in virtual))
        if len(occupied_wires) != 2 or len(virtual_wires) != 2:
            raise RuntimeError(
                f"Cannot classify double excitation index={index}, wires={wires}"
            )
        candidate_info[index] = (
            occupied_wires,
            virtual_wires,
            wires,
        )
        double_indices.append(index)

    return PoolDefinition(
        n_qubits=n_qubits,
        active_electrons=active_electrons,
        hf=hf,
        pool=tuple(pool),
        double_indices=tuple(double_indices),
        candidate_info=candidate_info,
        occupied_pairs=tuple(combinations(sorted(occupied), 2)),
        virtual_pairs=tuple(combinations(sorted(virtual), 2)),
    )


def normalize_candidate_base(base: np.ndarray) -> np.ndarray:
    base = np.asarray(base, dtype=np.float64).reshape(-1)
    if not base.size:
        raise RuntimeError("A step contains no remaining candidates")
    maximum = max(float(np.max(base)), 1e-12)
    return (base / maximum).astype(np.float32)


def recover_orbital_occupations(
    features: np.ndarray,
    candidate_indices: Sequence[int],
    pool: PoolDefinition,
) -> np.ndarray:
    sums = np.zeros(pool.n_qubits, dtype=np.float64)
    counts = np.zeros(pool.n_qubits, dtype=np.float64)

    for row, candidate_index in zip(features, candidate_indices):
        occupied_pair, virtual_pair, _ = pool.candidate_info[int(candidate_index)]
        i, j = occupied_pair
        a, b = virtual_pair
        for orbital, value in (
            (i, row[1]),
            (j, row[2]),
            (a, row[3]),
            (b, row[4]),
        ):
            sums[orbital] += float(value)
            counts[orbital] += 1.0

    occupations = pool.hf.astype(np.float64)
    visible = counts > 0
    occupations[visible] = sums[visible] / counts[visible]
    return occupations.astype(np.float32)


def recover_pair_observables(
    features: np.ndarray,
    candidate_indices: Sequence[int],
    pool: PoolDefinition,
) -> tuple[np.ndarray, np.ndarray]:
    """Return dense pair-density and |1-RDM| summaries."""
    density_sum = np.zeros((pool.n_qubits, pool.n_qubits), dtype=np.float64)
    density_count = np.zeros_like(density_sum)
    one_sum = np.zeros_like(density_sum)
    one_count = np.zeros_like(density_sum)

    def add(
        matrix_sum: np.ndarray,
        matrix_count: np.ndarray,
        left: int,
        right: int,
        value: float,
    ) -> None:
        matrix_sum[left, right] += value
        matrix_sum[right, left] += value
        matrix_count[left, right] += 1.0
        matrix_count[right, left] += 1.0

    for row, candidate_index in zip(features, candidate_indices):
        occupied_pair, virtual_pair, _ = pool.candidate_info[int(candidate_index)]
        i, j = occupied_pair
        a, b = virtual_pair

        for (left, right), value in zip(
            ((i, j), (a, b), (i, a), (i, b), (j, a), (j, b)),
            row[10:16],
        ):
            add(density_sum, density_count, left, right, float(value))

        for (left, right), value in zip(
            ((i, a), (i, b), (j, a), (j, b)),
            row[6:10],
        ):
            add(one_sum, one_count, left, right, float(value))

    density = np.divide(
        density_sum,
        density_count,
        out=np.zeros_like(density_sum),
        where=density_count > 0,
    )
    one = np.divide(
        one_sum,
        one_count,
        out=np.zeros_like(one_sum),
        where=one_count > 0,
    )
    return density.astype(np.float32), one.astype(np.float32)


def build_step_graph(
    example: dict[str, Any],
    molecule_index: int,
    pool: PoolDefinition,
    static_coupling: dict[int, float],
) -> HeteroData:
    candidate_indices = [
        int(value)
        for value in first_present(
            example,
            ("candidate_indices", "candidates", "candidate_ids"),
        )
    ]
    features = np.asarray(example["features"], dtype=np.float32)
    if features.shape != (len(candidate_indices), len(FEATURE_NAMES)):
        raise RuntimeError(
            f"Feature shape mismatch: {features.shape}, "
            f"candidates={len(candidate_indices)}"
        )

    base = normalize_candidate_base(np.asarray(example["base"], dtype=np.float32))
    gradient_norm = np.asarray(
        first_present(example, ("gradient_norm", "normalized_gradient")),
        dtype=np.float32,
    ).reshape(-1)
    residual_target = np.asarray(
        first_present(example, ("residual_target", "residual")),
        dtype=np.float32,
    ).reshape(-1)
    label = int(first_present(example, ("label", "target_position")))
    if not 0 <= label < len(candidate_indices):
        raise RuntimeError(f"Invalid target label {label}")

    occupied_pair_to_index = {
        pair: index for index, pair in enumerate(pool.occupied_pairs)
    }
    virtual_pair_to_index = {
        pair: index for index, pair in enumerate(pool.virtual_pairs)
    }

    occupations = recover_orbital_occupations(features, candidate_indices, pool)
    pair_density, abs_one_rdm = recover_pair_observables(
        features, candidate_indices, pool
    )

    remaining = set(candidate_indices)
    selected = set(pool.double_indices) - remaining
    selected_occurrence = np.zeros(pool.n_qubits, dtype=np.float32)
    selected_virtual_occurrence = np.zeros(pool.n_qubits, dtype=np.float32)
    for candidate_index in selected:
        occupied_pair, virtual_pair, _ = pool.candidate_info[candidate_index]
        for orbital in occupied_pair:
            selected_occurrence[orbital] += 1.0
        for orbital in virtual_pair:
            selected_virtual_occurrence[orbital] += 1.0
    denominator = max(len(selected), 1)
    selected_occurrence /= denominator
    selected_virtual_occurrence /= denominator

    orbital_position = np.linspace(
        -1.0, 1.0, pool.n_qubits, dtype=np.float32
    )
    orb_x = np.stack(
        (
            pool.hf.astype(np.float32),
            occupations,
            occupations - pool.hf.astype(np.float32),
            selected_occurrence,
            selected_virtual_occurrence,
            orbital_position,
        ),
        axis=1,
    )

    def pair_features(
        pairs: Sequence[tuple[int, int]],
        selected_pair_kind: str,
    ) -> np.ndarray:
        rows: list[list[float]] = []
        selected_pairs = {
            pool.candidate_info[index][0 if selected_pair_kind == "occ" else 1]
            for index in selected
        }
        for left, right in pairs:
            rows.append(
                [
                    float(pool.hf[left]),
                    float(pool.hf[right]),
                    float(occupations[left]),
                    float(occupations[right]),
                    float(occupations[left] + occupations[right]),
                    float(abs(occupations[left] - occupations[right])),
                    float(pair_density[left, right]),
                    float(abs_one_rdm[left, right]),
                    float((left, right) in selected_pairs),
                ]
            )
        return np.asarray(rows, dtype=np.float32)

    data = HeteroData()
    data["orb"].x = torch.from_numpy(orb_x)
    data["occ_pair"].x = torch.from_numpy(
        pair_features(pool.occupied_pairs, "occ")
    )
    data["virt_pair"].x = torch.from_numpy(
        pair_features(pool.virtual_pairs, "virt")
    )

    # Orbital membership relations.
    member_occ_src: list[int] = []
    member_occ_dst: list[int] = []
    for pair_index, (left, right) in enumerate(pool.occupied_pairs):
        member_occ_src.extend((left, right))
        member_occ_dst.extend((pair_index, pair_index))
    member_virt_src: list[int] = []
    member_virt_dst: list[int] = []
    for pair_index, (left, right) in enumerate(pool.virtual_pairs):
        member_virt_src.extend((left, right))
        member_virt_dst.extend((pair_index, pair_index))

    data["orb", "member_occ", "occ_pair"].edge_index = torch.tensor(
        [member_occ_src, member_occ_dst], dtype=torch.long
    )
    data["orb", "member_occ", "occ_pair"].edge_attr = torch.ones(
        (len(member_occ_src), 1), dtype=torch.float32
    )
    data["occ_pair", "rev_member_occ", "orb"].edge_index = torch.tensor(
        [member_occ_dst, member_occ_src], dtype=torch.long
    )
    data["occ_pair", "rev_member_occ", "orb"].edge_attr = torch.ones(
        (len(member_occ_src), 1), dtype=torch.float32
    )

    data["orb", "member_virt", "virt_pair"].edge_index = torch.tensor(
        [member_virt_src, member_virt_dst], dtype=torch.long
    )
    data["orb", "member_virt", "virt_pair"].edge_attr = torch.ones(
        (len(member_virt_src), 1), dtype=torch.float32
    )
    data["virt_pair", "rev_member_virt", "orb"].edge_index = torch.tensor(
        [member_virt_dst, member_virt_src], dtype=torch.long
    )
    data["virt_pair", "rev_member_virt", "orb"].edge_attr = torch.ones(
        (len(member_virt_src), 1), dtype=torch.float32
    )

    # Complete directed orbital graph carrying dynamic pair observables.
    orb_src: list[int] = []
    orb_dst: list[int] = []
    orb_edge_attr: list[list[float]] = []
    for left in range(pool.n_qubits):
        for right in range(pool.n_qubits):
            if left == right:
                continue
            orb_src.append(left)
            orb_dst.append(right)
            orb_edge_attr.append(
                [
                    float(pair_density[left, right]),
                    float(abs_one_rdm[left, right]),
                ]
            )
    data["orb", "couple", "orb"].edge_index = torch.tensor(
        [orb_src, orb_dst], dtype=torch.long
    )
    data["orb", "couple", "orb"].edge_attr = torch.tensor(
        orb_edge_attr, dtype=torch.float32
    )

    # Fixed spin-allowed double-excitation topology.  This relation is
    # identical at every ADAPT step, so message passing cannot infer the
    # trajectory depth merely from missing candidate edges.
    pool_src: list[int] = []
    pool_dst: list[int] = []
    pool_attr: list[list[float]] = []
    for candidate_index in pool.double_indices:
        occupied_pair, virtual_pair, _ = pool.candidate_info[candidate_index]
        pool_src.append(occupied_pair_to_index[occupied_pair])
        pool_dst.append(virtual_pair_to_index[virtual_pair])
        if candidate_index not in static_coupling:
            raise RuntimeError(
                f"Static coupling missing for candidate {candidate_index}"
            )
        pool_attr.append([float(static_coupling[candidate_index])])

    fixed_pool_edge_index = torch.tensor(
        [pool_src, pool_dst], dtype=torch.long
    )
    data["occ_pair", "pool", "virt_pair"].edge_index = fixed_pool_edge_index
    data["occ_pair", "pool", "virt_pair"].edge_attr = torch.tensor(
        pool_attr, dtype=torch.float32
    )
    data["virt_pair", "rev_pool", "occ_pair"].edge_index = torch.flip(
        fixed_pool_edge_index, dims=(0,)
    )
    data["virt_pair", "rev_pool", "occ_pair"].edge_attr = torch.tensor(
        pool_attr, dtype=torch.float32
    )

    # Remaining double excitations are readout edges.  They are deliberately
    # excluded from message passing; their dynamic attributes enter only the
    # edge residual head.
    candidate_src: list[int] = []
    candidate_dst: list[int] = []
    for candidate_index in candidate_indices:
        occupied_pair, virtual_pair, _ = pool.candidate_info[candidate_index]
        candidate_src.append(occupied_pair_to_index[occupied_pair])
        candidate_dst.append(virtual_pair_to_index[virtual_pair])

    candidate_edge_index = torch.tensor(
        [candidate_src, candidate_dst], dtype=torch.long
    )
    data["occ_pair", "candidate", "virt_pair"].edge_index = candidate_edge_index
    data["occ_pair", "candidate", "virt_pair"].edge_attr = torch.from_numpy(
        features
    )
    data["virt_pair", "rev_candidate", "occ_pair"].edge_index = torch.flip(
        candidate_edge_index, dims=(0,)
    )
    data["virt_pair", "rev_candidate", "occ_pair"].edge_attr = torch.from_numpy(
        features.copy()
    )

    store = data["occ_pair", "candidate", "virt_pair"]
    store.base = torch.from_numpy(base)
    store.gradient_norm = torch.from_numpy(gradient_norm)
    store.residual_target = torch.from_numpy(residual_target)
    target = torch.zeros(len(candidate_indices), dtype=torch.bool)
    target[label] = True
    store.is_target = target
    store.candidate_index = torch.tensor(candidate_indices, dtype=torch.long)

    data.molecule_index = torch.tensor([molecule_index], dtype=torch.long)
    data.step_index = torch.tensor(
        [int(example.get("step", example.get("step_index", -1)))],
        dtype=torch.long,
    )
    return data


def build_graph_cache(
    source_cache: Path,
    graph_cache: Path,
) -> dict[str, Any]:
    payload = load_pickle(source_cache)

    if "examples" not in payload:
        raise RuntimeError("Source cache has no examples payload")

    signature = payload.get("signature")
    if not isinstance(signature, dict):
        raise RuntimeError("Source cache has no signature dictionary")

    if "split" not in signature:
        raise RuntimeError("Source cache signature has no split payload")

    source_feature_names = tuple(
        signature.get("feature_names", FEATURE_NAMES)
    )
    if source_feature_names != FEATURE_NAMES:
        raise RuntimeError(
            "The source cache is not the expected 26-D protocol. "
            f"Found {len(source_feature_names)} features."
        )

    examples = payload["examples"]
    split = signature["split"]
    molecules = sorted(
        {
            str(example["molecule"])
            for split_examples in examples.values()
            for example in split_examples
        }
    )
    molecule_to_index = {
        molecule: index for index, molecule in enumerate(molecules)
    }

    # The current experiment is the (6, 6) active space.
    pool = make_pool(n_qubits=12, active_electrons=6)

    # Recover one fixed coupling vector per molecule from its earliest ADAPT
    # step, where the full remaining pool is present.
    earliest_examples: dict[str, dict[str, Any]] = {}
    for split_examples in examples.values():
        for example in split_examples:
            molecule = str(example["molecule"])
            step = int(example.get("step", example.get("step_index", 0)))
            previous = earliest_examples.get(molecule)
            if previous is None or step < int(
                previous.get("step", previous.get("step_index", 0))
            ):
                earliest_examples[molecule] = example

    static_couplings: dict[str, dict[int, float]] = {}
    for molecule, example in earliest_examples.items():
        candidate_indices = [
            int(value)
            for value in first_present(
                example,
                ("candidate_indices", "candidates", "candidate_ids"),
            )
        ]
        features = np.asarray(example["features"], dtype=np.float32)
        mapping = {
            candidate_index: float(features[position, 0])
            for position, candidate_index in enumerate(candidate_indices)
        }
        missing = sorted(set(pool.double_indices) - set(mapping))
        if missing:
            raise RuntimeError(
                f"Earliest step for {molecule} is missing "
                f"{len(missing)} pool candidates"
            )
        static_couplings[molecule] = mapping

    graphs: dict[str, list[HeteroData]] = {
        name: [] for name in ("train", "validation", "test")
    }

    started = time.perf_counter()
    total = sum(len(values) for values in examples.values())
    completed = 0
    for split_name in graphs:
        for example in examples[split_name]:
            molecule = str(example["molecule"])
            graphs[split_name].append(
                build_step_graph(
                    example,
                    molecule_to_index[molecule],
                    pool,
                    static_couplings[molecule],
                )
            )
            completed += 1
            if completed % 50 == 0 or completed == total:
                print(
                    f"GRAPH {completed}/{total} "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )

    graph_payload = {
        "protocol_version": PROTOCOL_VERSION,
        "source_cache": str(source_cache),
        "source_cache_sha256": sha256_file(source_cache),
        "feature_names": FEATURE_NAMES,
        "split": split,
        "molecules": molecules,
        "graphs": graphs,
        "counts": {key: len(value) for key, value in graphs.items()},
    }
    save_pickle(graph_cache, graph_payload)
    return graph_payload


def load_or_build_graph_cache(
    source_cache: Path,
    graph_cache: Path,
    rebuild: bool,
) -> dict[str, Any]:
    source_hash = sha256_file(source_cache)
    if graph_cache.exists() and not rebuild:
        payload = load_pickle(graph_cache)
        if (
            int(payload.get("protocol_version", -1)) == PROTOCOL_VERSION
            and payload.get("source_cache_sha256") == source_hash
            and tuple(payload.get("feature_names", ())) == FEATURE_NAMES
        ):
            return payload
        print("Graph cache signature changed; rebuilding.", flush=True)
    return build_graph_cache(source_cache, graph_cache)


def concatenate(values: Iterable[torch.Tensor]) -> torch.Tensor:
    tensors = [value.detach().cpu().float() for value in values if value.numel()]
    if not tensors:
        raise RuntimeError("Cannot fit scaler from an empty tensor sequence")
    return torch.cat(tensors, dim=0)


def fit_scalers(train_graphs: Sequence[HeteroData]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    values = {
        "orb": concatenate(graph["orb"].x for graph in train_graphs),
        "occ_pair": concatenate(graph["occ_pair"].x for graph in train_graphs),
        "virt_pair": concatenate(graph["virt_pair"].x for graph in train_graphs),
        "candidate": concatenate(
            graph["occ_pair", "candidate", "virt_pair"].edge_attr
            for graph in train_graphs
        ),
        "pool_edge": concatenate(
            graph["occ_pair", "pool", "virt_pair"].edge_attr
            for graph in train_graphs
        ),
        "orb_edge": concatenate(
            graph["orb", "couple", "orb"].edge_attr
            for graph in train_graphs
        ),
    }
    scalers: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key, tensor in values.items():
        mean = tensor.mean(dim=0)
        scale = tensor.std(dim=0, unbiased=False)
        scale = torch.where(scale < 1e-8, torch.ones_like(scale), scale)
        scalers[key] = (mean, scale)
    return scalers


class ResidualHeteroGNN(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        layers: int,
        heads: int,
        stage: str,
        scalers: dict[str, tuple[torch.Tensor, torch.Tensor]],
        alpha_max: float = 0.25,
        alpha_initial: float = 0.05,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if stage not in STAGES:
            raise KeyError(stage)
        if not 0.0 < alpha_initial < alpha_max:
            raise ValueError("alpha_initial must be between 0 and alpha_max")

        self.stage = stage
        self.stage_config = STAGES[stage]
        self.hidden_dim = hidden_dim
        self.alpha_max = float(alpha_max)
        alpha_ratio = alpha_initial / alpha_max
        self.alpha_logit = nn.Parameter(
            torch.tensor(math.log(alpha_ratio / (1.0 - alpha_ratio)))
        )
        self.dropout = float(dropout)

        for key, (mean, scale) in scalers.items():
            self.register_buffer(f"{key}_mean", mean.clone())
            self.register_buffer(f"{key}_scale", scale.clone())

        self.node_encoders = nn.ModuleDict(
            {
                "orb": Linear(-1, hidden_dim),
                "occ_pair": Linear(-1, hidden_dim),
                "virt_pair": Linear(-1, hidden_dim),
            }
        )

        metadata_relations = (
            ("orb", "couple", "orb"),
            ("orb", "member_occ", "occ_pair"),
            ("occ_pair", "rev_member_occ", "orb"),
            ("orb", "member_virt", "virt_pair"),
            ("virt_pair", "rev_member_virt", "orb"),
            ("occ_pair", "pool", "virt_pair"),
            ("virt_pair", "rev_pool", "occ_pair"),
        )

        convs: list[HeteroConv] = []
        norms: list[nn.ModuleDict] = []
        for _ in range(layers):
            relation_convs = {}
            for relation in metadata_relations:
                if relation[1] == "couple":
                    edge_dim = 2
                elif relation[1] in {
                    "member_occ",
                    "rev_member_occ",
                    "member_virt",
                    "rev_member_virt",
                    "pool",
                    "rev_pool",
                }:
                    edge_dim = 1
                else:
                    raise RuntimeError(f"Unhandled relation: {relation}")
                relation_convs[relation] = GATv2Conv(
                    (-1, -1),
                    hidden_dim,
                    heads=heads,
                    concat=False,
                    edge_dim=edge_dim,
                    add_self_loops=False,
                    dropout=dropout,
                )
            convs.append(HeteroConv(relation_convs, aggr="sum"))
            norms.append(
                nn.ModuleDict(
                    {
                        "orb": nn.LayerNorm(hidden_dim),
                        "occ_pair": nn.LayerNorm(hidden_dim),
                        "virt_pair": nn.LayerNorm(hidden_dim),
                    }
                )
            )
        self.convs = nn.ModuleList(convs)
        self.norms = nn.ModuleList(norms)

        self.candidate_edge_encoder = nn.Sequential(
            nn.Linear(len(FEATURE_NAMES), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.residual_head = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def _normalize(self, key: str, value: torch.Tensor) -> torch.Tensor:
        mean = getattr(self, f"{key}_mean").to(value.device)
        scale = getattr(self, f"{key}_scale").to(value.device)
        return (value - mean) / scale

    def _masked_candidate_features(self, value: torch.Tensor) -> torch.Tensor:
        normalized = self._normalize("candidate", value)
        visible = torch.zeros(
            len(FEATURE_NAMES),
            dtype=normalized.dtype,
            device=normalized.device,
        )
        visible[list(self.stage_config["candidate_columns"])] = 1.0
        return normalized * visible

    def _masked_orb_features(self, value: torch.Tensor) -> torch.Tensor:
        normalized = self._normalize("orb", value)
        visible = torch.zeros(
            value.shape[-1],
            dtype=normalized.dtype,
            device=normalized.device,
        )
        visible[list(self.stage_config["orb_columns"])] = 1.0
        return normalized * visible

    def _masked_pair_features(
        self,
        key: str,
        value: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self._normalize(key, value)
        visible = torch.zeros(
            value.shape[-1],
            dtype=normalized.dtype,
            device=normalized.device,
        )
        visible[list(self.stage_config["pair_columns"])] = 1.0
        return normalized * visible

    def forward(
        self,
        data: Batch | HeteroData,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        candidate_relation = ("occ_pair", "candidate", "virt_pair")
        pool_relation = ("occ_pair", "pool", "virt_pair")
        reverse_pool = ("virt_pair", "rev_pool", "occ_pair")

        node_inputs = {
            "orb": self._masked_orb_features(data["orb"].x.float()),
            "occ_pair": self._masked_pair_features(
                "occ_pair", data["occ_pair"].x.float()
            ),
            "virt_pair": self._masked_pair_features(
                "virt_pair", data["virt_pair"].x.float()
            ),
        }
        x_dict = {
            node_type: F.silu(self.node_encoders[node_type](value))
            for node_type, value in node_inputs.items()
        }

        candidate_features = self._masked_candidate_features(
            data[candidate_relation].edge_attr.float()
        )

        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor] = {}
        for relation in data.edge_types:
            edge_attr = data[relation].edge_attr.float()
            if relation in (pool_relation, reverse_pool):
                edge_attr = self._normalize("pool_edge", edge_attr)
            elif relation == ("orb", "couple", "orb"):
                edge_attr = self._normalize("orb_edge", edge_attr)
                if not self.stage_config["use_orb_state_edges"]:
                    edge_attr = torch.zeros_like(edge_attr)
            edge_attr_dict[relation] = edge_attr

        for conv, norms in zip(self.convs, self.norms):
            updated = conv(
                x_dict,
                data.edge_index_dict,
                edge_attr_dict=edge_attr_dict,
            )
            x_dict = {
                node_type: norms[node_type](
                    x_dict[node_type]
                    + F.dropout(
                        F.silu(updated[node_type]),
                        p=self.dropout,
                        training=self.training,
                    )
                )
                for node_type in x_dict
            }

        candidate_edge_index = data[candidate_relation].edge_index
        source = candidate_edge_index[0]
        destination = candidate_edge_index[1]
        source_embedding = x_dict["occ_pair"][source]
        destination_embedding = x_dict["virt_pair"][destination]
        edge_embedding = self.candidate_edge_encoder(candidate_features)

        # Batch vectors exist after PyG batching.  For a single HeteroData,
        # synthesize all-zero graph IDs.
        if hasattr(data["occ_pair"], "batch"):
            occ_batch = data["occ_pair"].batch
            orb_batch = data["orb"].batch
            virt_batch = data["virt_pair"].batch
        else:
            occ_batch = torch.zeros(
                data["occ_pair"].num_nodes,
                dtype=torch.long,
                device=source.device,
            )
            orb_batch = torch.zeros(
                data["orb"].num_nodes,
                dtype=torch.long,
                device=source.device,
            )
            virt_batch = torch.zeros(
                data["virt_pair"].num_nodes,
                dtype=torch.long,
                device=source.device,
            )

        candidate_graph = occ_batch[source]
        orb_global = global_mean_pool(x_dict["orb"], orb_batch)
        occ_global = global_mean_pool(x_dict["occ_pair"], occ_batch)
        virt_global = global_mean_pool(x_dict["virt_pair"], virt_batch)
        graph_global = self.global_encoder(
            torch.cat((orb_global, occ_global, virt_global), dim=-1)
        )
        candidate_global = graph_global[candidate_graph]

        readout = torch.cat(
            (
                source_embedding,
                destination_embedding,
                source_embedding * destination_embedding,
                edge_embedding,
                candidate_global,
            ),
            dim=-1,
        )
        raw_residual = self.residual_head(readout).squeeze(-1)
        alpha = self.alpha_max * torch.sigmoid(self.alpha_logit)
        predicted_residual = alpha * torch.tanh(raw_residual)
        base = data[candidate_relation].base.float()
        scores = base + predicted_residual
        return scores, predicted_residual, candidate_graph


def graph_losses(
    scores: torch.Tensor,
    predicted_residual: torch.Tensor,
    candidate_graph: torch.Tensor,
    batch: Batch | HeteroData,
    soft_temperature: float,
    residual_weight: float,
    soft_rank_weight: float,
    preserve_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    relation = ("occ_pair", "candidate", "virt_pair")
    target_mask = batch[relation].is_target.bool()
    exact = batch[relation].gradient_norm.float()
    residual_target = batch[relation].residual_target.float()

    hard_losses = []
    soft_losses = []
    residual_losses = []
    preserve_losses = []

    for graph_id in torch.unique(candidate_graph, sorted=True):
        mask = candidate_graph == graph_id
        local_scores = scores[mask]
        local_target = torch.nonzero(
            target_mask[mask], as_tuple=False
        ).reshape(-1)
        if local_target.numel() != 1:
            raise RuntimeError(
                f"Graph {int(graph_id)} has {local_target.numel()} targets"
            )
        hard_losses.append(
            F.cross_entropy(
                local_scores.unsqueeze(0),
                local_target[:1],
            )
        )

        target_distribution = F.softmax(
            exact[mask] / soft_temperature,
            dim=0,
        )
        soft_losses.append(
            -(target_distribution * F.log_softmax(
                local_scores / soft_temperature, dim=0
            )).sum()
        )
        residual_losses.append(
            F.smooth_l1_loss(
                predicted_residual[mask],
                residual_target[mask],
            )
        )
        preserve_losses.append(
            predicted_residual[mask].square().mean()
        )

    hard = torch.stack(hard_losses).mean()
    soft = torch.stack(soft_losses).mean()
    residual = torch.stack(residual_losses).mean()
    preserve = torch.stack(preserve_losses).mean()
    total = (
        hard
        + soft_rank_weight * soft
        + residual_weight * residual
        + preserve_weight * preserve
    )
    return total, {
        "hard": float(hard.detach()),
        "soft": float(soft.detach()),
        "residual": float(residual.detach()),
        "preserve": float(preserve.detach()),
        "total": float(total.detach()),
    }


def ndcg_at_k(exact: np.ndarray, predicted_order: np.ndarray, k: int) -> float:
    k = min(k, exact.size)
    if k <= 0:
        return float("nan")
    relevance = exact[predicted_order[:k]]
    gains = np.power(2.0, relevance) - 1.0
    discounts = np.log2(np.arange(2, k + 2, dtype=np.float64))
    dcg = float(np.sum(gains / discounts))

    ideal = np.argsort(-exact, kind="stable")
    ideal_relevance = exact[ideal[:k]]
    ideal_gains = np.power(2.0, ideal_relevance) - 1.0
    idcg = float(np.sum(ideal_gains / discounts))
    return dcg / idcg if idcg > 0 else 1.0


def summarize_step_records(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    ranks = np.asarray([record["rank"] for record in records], dtype=np.float64)
    spearman_values = np.asarray(
        [record["spearman"] for record in records], dtype=np.float64
    )
    ndcg5 = np.asarray([record["ndcg5"] for record in records], dtype=np.float64)
    ndcg10 = np.asarray([record["ndcg10"] for record in records], dtype=np.float64)
    return {
        "n_steps": int(ranks.size),
        "top1": float(np.mean(ranks <= 1)),
        "top3": float(np.mean(ranks <= 3)),
        "top5": float(np.mean(ranks <= 5)),
        "top10": float(np.mean(ranks <= 10)),
        "mrr": float(np.mean(1.0 / ranks)),
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
        "mean_spearman": float(np.nanmean(spearman_values)),
        "mean_ndcg5": float(np.nanmean(ndcg5)),
        "mean_ndcg10": float(np.nanmean(ndcg10)),
    }


@torch.no_grad()
def evaluate(
    model: ResidualHeteroGNN | None,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    if model is not None:
        model.eval()

    records: list[dict[str, Any]] = []
    relation = ("occ_pair", "candidate", "virt_pair")

    for batch in loader:
        batch = batch.to(device)
        if model is None:
            scores = batch[relation].base.float()
            source = batch[relation].edge_index[0]
            if hasattr(batch["occ_pair"], "batch"):
                candidate_graph = batch["occ_pair"].batch[source]
            else:
                candidate_graph = torch.zeros_like(source)
        else:
            scores, _, candidate_graph = model(batch)

        target_mask = batch[relation].is_target.bool()
        exact = batch[relation].gradient_norm.float()

        molecule_indices = batch.molecule_index.reshape(-1).detach().cpu().numpy()
        step_indices = batch.step_index.reshape(-1).detach().cpu().numpy()

        for graph_id in torch.unique(candidate_graph, sorted=True):
            graph_int = int(graph_id)
            mask = candidate_graph == graph_id
            local_scores = scores[mask].detach().cpu().numpy()
            local_exact = exact[mask].detach().cpu().numpy()
            local_target = np.flatnonzero(
                target_mask[mask].detach().cpu().numpy()
            )
            if local_target.size != 1:
                raise RuntimeError(
                    f"Graph {graph_int} has {local_target.size} targets"
                )
            order = np.argsort(-local_scores, kind="stable")
            rank = int(np.flatnonzero(order == local_target[0])[0]) + 1

            if local_scores.size > 1:
                correlation = float(
                    spearmanr(local_scores, local_exact).statistic
                )
            else:
                correlation = 1.0
            records.append(
                {
                    "molecule_index": int(molecule_indices[graph_int]),
                    "step": int(step_indices[graph_int]),
                    "rank": rank,
                    "spearman": correlation,
                    "ndcg5": ndcg_at_k(local_exact, order, 5),
                    "ndcg10": ndcg_at_k(local_exact, order, 10),
                }
            )

    return summarize_step_records(records), records


def train_stage_seed(
    stage: str,
    seed: int,
    graph_payload: dict[str, Any],
    scalers: dict[str, tuple[torch.Tensor, torch.Tensor]],
    args: argparse.Namespace,
    device: torch.device,
    model_dir: Path,
) -> dict[str, Any]:
    set_seed(seed)
    model = ResidualHeteroGNN(
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        heads=args.heads,
        stage=stage,
        scalers=scalers,
        alpha_max=args.alpha_max,
        alpha_initial=args.alpha_initial,
        dropout=args.dropout,
    ).to(device)

    train_loader = DataLoader(
        graph_payload["graphs"]["train"],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        graph_payload["graphs"]["validation"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        graph_payload["graphs"]["test"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Materialize all lazy PyG/Linear parameters before constructing the
    # optimizer and before snapshotting the exact zero-residual baseline.
    initialization_batch = next(iter(train_loader)).to(device)
    model.eval()
    with torch.no_grad():
        model(initialization_batch)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    baseline_validation, _ = evaluate(None, validation_loader, device)
    best_mrr = baseline_validation["mrr"]
    best_epoch = -1
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history = [
        {
            "epoch": -1,
            "validation_mrr": best_mrr,
            "alpha": float(
                model.alpha_max * torch.sigmoid(model.alpha_logit).detach().cpu()
            ),
        }
    ]

    for epoch in range(args.epochs):
        model.train()
        epoch_losses = defaultdict(float)
        batches = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            scores, predicted_residual, candidate_graph = model(batch)
            loss, parts = graph_losses(
                scores,
                predicted_residual,
                candidate_graph,
                batch,
                soft_temperature=args.soft_temperature,
                residual_weight=args.residual_weight,
                soft_rank_weight=args.soft_rank_weight,
                preserve_weight=args.preserve_weight,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss: stage={stage}, seed={seed}, epoch={epoch}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.gradient_clip
            )
            optimizer.step()
            for key, value in parts.items():
                epoch_losses[key] += value
            batches += 1

        validation_metrics, _ = evaluate(
            model, validation_loader, device
        )
        alpha = float(
            model.alpha_max * torch.sigmoid(model.alpha_logit).detach().cpu()
        )
        record = {
            "epoch": epoch,
            "validation_mrr": validation_metrics["mrr"],
            "validation_top1": validation_metrics["top1"],
            "validation_spearman": validation_metrics["mean_spearman"],
            "alpha": alpha,
            "loss": {
                key: value / max(batches, 1)
                for key, value in epoch_losses.items()
            },
        }
        history.append(record)

        if (
            validation_metrics["mrr"]
            > best_mrr + args.early_stop_min_delta
        ):
            best_mrr = validation_metrics["mrr"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"GNN stage={stage} seed={seed} epoch={epoch:03d} "
            f"loss={record['loss'].get('total', float('nan')):.6f} "
            f"val_top1={validation_metrics['top1']:.6f} "
            f"val_mrr={validation_metrics['mrr']:.6f} "
            f"val_spearman={validation_metrics['mean_spearman']:.6f} "
            f"best_epoch={best_epoch} alpha={alpha:.5f}",
            flush=True,
        )

        if (
            args.early_stop_patience > 0
            and epochs_without_improvement
            >= args.early_stop_patience
        ):
            print(
                f"EARLY_STOP stage={stage} seed={seed} "
                f"epoch={epoch} best_epoch={best_epoch} "
                f"best_val_mrr={best_mrr:.6f} "
                f"patience={args.early_stop_patience}",
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    validation_metrics, validation_records = evaluate(
        model, validation_loader, device
    )
    test_metrics, test_records = evaluate(model, test_loader, device)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{stage}_seed{seed}.pt"
    torch.save(
        {
            "protocol_version": PROTOCOL_VERSION,
            "stage": stage,
            "seed": seed,
            "best_epoch": best_epoch,
            "state_dict": model.state_dict(),
            "scalers": scalers,
            "config": vars(args),
        },
        model_path,
    )

    print(
        f"SELECT stage={stage} seed={seed} best_epoch={best_epoch} "
        f"val_mrr={validation_metrics['mrr']:.6f} "
        f"test_top1={test_metrics['top1']:.6f} "
        f"test_mrr={test_metrics['mrr']:.6f} "
        f"test_spearman={test_metrics['mean_spearman']:.6f}",
        flush=True,
    )
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "validation": validation_metrics,
        "test": test_metrics,
        "validation_records": validation_records,
        "test_records": test_records,
        "history": history,
        "model_path": str(model_path),
    }


def aggregate_seed_results(
    records: Sequence[dict[str, Any]],
    split: str,
) -> dict[str, dict[str, float]]:
    result = {}
    for metric in RANK_METRICS:
        values = np.asarray(
            [record[split][metric] for record in records],
            dtype=np.float64,
        )
        result[metric] = {
            "mean": float(values.mean()),
            "std_population": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return result


def write_summary_csv(
    path: Path,
    baseline: dict[str, float],
    stages: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "stage",
                "metric",
                "mean",
                "std_population",
                "baseline",
                "delta_vs_baseline",
            ),
        )
        writer.writeheader()
        for metric in RANK_METRICS:
            writer.writerow(
                {
                    "stage": "coupling",
                    "metric": metric,
                    "mean": baseline[metric],
                    "std_population": 0.0,
                    "baseline": baseline[metric],
                    "delta_vs_baseline": 0.0,
                }
            )
        for stage, payload in stages.items():
            for metric in RANK_METRICS:
                aggregate = payload["test_aggregate"][metric]
                writer.writerow(
                    {
                        "stage": stage,
                        "metric": metric,
                        "mean": aggregate["mean"],
                        "std_population": aggregate["std_population"],
                        "baseline": baseline[metric],
                        "delta_vs_baseline": (
                            aggregate["mean"] - baseline[metric]
                        ),
                    }
                )


def parse_seeds(value: str) -> tuple[int, ...]:
    seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("At least one seed is required")
    return seeds


def parse_stages(value: str) -> tuple[str, ...]:
    if value.strip().lower() == "all":
        return tuple(STAGES)
    stages = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown stages: {unknown}")
    return stages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-cache", type=Path, default=DEFAULT_SOURCE_CACHE)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--graph-cache", type=Path, default=None)
    parser.add_argument("--rebuild-graphs", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--stages", type=parse_stages, default=tuple(STAGES))
    parser.add_argument("--seeds", type=parse_seeds, default=tuple(range(10)))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--alpha-max", type=float, default=0.25)
    parser.add_argument("--alpha-initial", type=float, default=0.05)
    parser.add_argument("--soft-temperature", type=float, default=0.20)
    parser.add_argument("--soft-rank-weight", type=float, default=0.25)
    parser.add_argument("--residual-weight", type=float, default=0.10)
    parser.add_argument("--preserve-weight", type=float, default=0.01)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=20,
        help="Stop after this many epochs without validation-MRR improvement; 0 disables.",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation-MRR increase required to reset early stopping.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use tiny graph subsets and one seed/epoch for an interface test.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.quick:
        args.seeds = (0, 1)
        args.epochs = min(args.epochs, 25)
    if args.smoke:
        args.seeds = (0,)
        args.epochs = 1
        args.stages = ("static_graph", "full_context")

    source_cache = args.source_cache.expanduser().resolve()
    outdir = args.outdir.expanduser().resolve()
    graph_cache = (
        args.graph_cache.expanduser().resolve()
        if args.graph_cache is not None
        else outdir / "graph_cache_protocol8.pkl"
    )
    if not source_cache.is_file():
        raise FileNotFoundError(source_cache)

    outdir.mkdir(parents=True, exist_ok=True)
    graph_payload = load_or_build_graph_cache(
        source_cache=source_cache,
        graph_cache=graph_cache,
        rebuild=args.rebuild_graphs,
    )

    if args.smoke:
        graph_payload = copy.deepcopy(graph_payload)
        for split_name, limit in (
            ("train", 16),
            ("validation", 8),
            ("test", 8),
        ):
            graph_payload["graphs"][split_name] = graph_payload["graphs"][
                split_name
            ][:limit]

    scalers = fit_scalers(graph_payload["graphs"]["train"])

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)
    print(f"DEVICE {device}", flush=True)
    print(
        "GRAPH_COUNTS "
        + " ".join(
            f"{key}={len(value)}"
            for key, value in graph_payload["graphs"].items()
        ),
        flush=True,
    )

    baseline_loader = DataLoader(
        graph_payload["graphs"]["test"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    baseline_test, baseline_records = evaluate(
        None, baseline_loader, device
    )
    print(
        "BASELINE "
        + " ".join(
            f"{metric}={baseline_test[metric]:.6f}"
            for metric in ("top1", "top3", "top5", "mrr", "mean_spearman", "mean_ndcg10")
        ),
        flush=True,
    )

    stage_results: dict[str, Any] = {}
    model_dir = outdir / "models"
    for stage in args.stages:
        by_seed = [
            train_stage_seed(
                stage=stage,
                seed=seed,
                graph_payload=graph_payload,
                scalers=scalers,
                args=args,
                device=device,
                model_dir=model_dir,
            )
            for seed in args.seeds
        ]
        stage_results[stage] = {
            "by_seed": by_seed,
            "validation_aggregate": aggregate_seed_results(
                by_seed, "validation"
            ),
            "test_aggregate": aggregate_seed_results(by_seed, "test"),
        }

    result = {
        "protocol_version": PROTOCOL_VERSION,
        "timestamp_unix": time.time(),
        "source_cache": str(source_cache),
        "source_cache_sha256": sha256_file(source_cache),
        "graph_cache": str(graph_cache),
        "device": str(device),
        "config": {
            key: (
                list(value)
                if isinstance(value, tuple)
                else str(value)
                if isinstance(value, Path)
                else value
            )
            for key, value in vars(args).items()
        },
        "feature_names": FEATURE_NAMES,
        "stage_definitions": STAGES,
        "split": graph_payload["split"],
        "graph_counts": {
            key: len(value)
            for key, value in graph_payload["graphs"].items()
        },
        "baseline_test": baseline_test,
        "baseline_test_records": baseline_records,
        "stages": stage_results,
    }

    json_path = outdir / "residual_gnn_results.json"
    csv_path = outdir / "residual_gnn_summary.csv"
    json_path.write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_summary_csv(csv_path, baseline_test, stage_results)
    print(f"JSON {json_path}", flush=True)
    print(f"CSV {csv_path}", flush=True)
    print("STATUS SUCCESS", flush=True)


if __name__ == "__main__":
    main()
