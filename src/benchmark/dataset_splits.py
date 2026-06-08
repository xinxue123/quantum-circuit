from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


# Canonical labels are aligned to the assets that actually exist in this repo
# (trajectory filenames + current mol_db entries). This avoids paper/code/result
# mismatches without fabricating new molecule assets.
CANONICAL_NAME_MAP: Dict[str, str] = {
    "NH3": "NH3",
    "H3N": "NH3",
    "CH4O": "CH4O",
    "CH3OH": "CH4O",
    "CHN": "CHN",
    "HCN": "CHN",
}


@dataclass(frozen=True)
class DatasetProtocol:
    name: str
    description: str
    train: List[str]
    id_eval: List[str]
    ood_eval: List[str]

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def canonicalize_molecule_name(name: str) -> str:
    key = name.strip()
    return CANONICAL_NAME_MAP.get(key, key)


def dedupe_molecules(names: Iterable[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for name in names:
        canonical = canonicalize_molecule_name(name)
        if canonical not in seen:
            seen.add(canonical)
            ordered.append(canonical)
    return ordered


def strip_trajectory_suffix(name_or_path: str) -> str:
    stem = Path(name_or_path).stem
    for suffix in ("_adapt", "_bc"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return canonicalize_molecule_name(stem)


def list_available_trajectory_molecules(traj_dir: str | Path) -> List[str]:
    traj_path = Path(traj_dir)
    files = sorted(list(traj_path.glob("*_adapt.json")) or list(traj_path.glob("*_bc.json")))
    return dedupe_molecules(strip_trajectory_suffix(path.name) for path in files)


def validate_protocol(protocol: DatasetProtocol, traj_dir: str | Path) -> Dict[str, List[str]]:
    available = set(list_available_trajectory_molecules(traj_dir))
    train = dedupe_molecules(protocol.train)
    id_eval = dedupe_molecules(protocol.id_eval)
    ood_eval = dedupe_molecules(protocol.ood_eval)
    return {
        "missing_train_trajectories": [mol for mol in train if mol not in available],
        "train": train,
        "id_eval": id_eval,
        "ood_eval": ood_eval,
        "all_eval": dedupe_molecules(id_eval + ood_eval),
    }


PROTOCOLS: Dict[str, DatasetProtocol] = {
    "c2h2_only": DatasetProtocol(
        name="c2h2_only",
        description="Diagnostic overfit protocol: train and evaluate only on the best C2H2 trajectory.",
        train=["C2H2"],
        id_eval=["C2H2"],
        ood_eval=[],
    ),
    "paper_small": DatasetProtocol(
        name="paper_small",
        description=(
            "Paper-aligned small benchmark: six training molecules and two larger unseen molecules."
        ),
        train=["H2O", "CH4", "NH3", "LiH", "HF", "C2H2"],
        id_eval=["H2O", "CH4", "NH3", "LiH", "HF", "C2H2"],
        ood_eval=["CH4O", "C2H6"],
    ),
    "expanded_idood": DatasetProtocol(
        name="expanded_idood",
        description=(
            "Expanded train/eval split using all currently available ADAPT trajectories for training "
            "and a chemically broader OOD panel for extrapolation."
        ),
        train=[
            "H2", "LiH", "H2O", "CH4", "NH3", "HF",
            "C2H2", "CH2O", "CO", "N2", "C2H4", "CO2", "CH4O",
        ],
        id_eval=[
            "H2", "LiH", "H2O", "CH4", "NH3", "HF",
            "C2H2", "CH2O", "CO", "N2", "C2H4", "CO2", "CH4O",
        ],
        ood_eval=[
            "C2H6", "CH3F", "CH3Cl", "HCl", "H2S", "PH3",
            "O3", "HCOOH", "H2CO", "C2H2_6e", "CH4_10e", "H2O_10e", "HF_10e",
        ],
    ),
    "small_to_large": DatasetProtocol(
        name="small_to_large",
        description=(
            "Extrapolation by size/active-space: train on 2e/4e systems, evaluate transfer to 6e/7o systems."
        ),
        train=["H2", "LiH", "H2O", "CH4", "NH3", "HF"],
        id_eval=["H2", "LiH", "H2O", "CH4", "NH3", "HF"],
        ood_eval=["C2H2", "CH2O", "CO", "N2", "C2H4", "CO2", "CH4O", "C2H6"],
    ),
    "chemistry_holdout": DatasetProtocol(
        name="chemistry_holdout",
        description=(
            "Cross-chemistry extrapolation: train on compact six-electron molecules and evaluate on richer functional groups."
        ),
        train=["C2H2", "CH2O", "CO", "N2", "C2H4", "CO2"],
        id_eval=["C2H2", "CH2O", "CO", "N2", "C2H4", "CO2"],
        ood_eval=["CH4O", "H2CO", "HCOOH", "O3", "CH3F", "CH3Cl", "H2S", "PH3"],
    ),
    "qc26_main": DatasetProtocol(
        name="qc26_main",
        description=(
            "Main large-scale protocol on the currently verified 25 unique trajectory molecules: "
            "train on 12 foundational small molecules, evaluate ID on the same panel, and test OOD transfer "
            "on 8 chemically broader holdouts. Active-space variants are intentionally excluded from the main OOD set."
        ),
        train=["H2", "LiH", "H2O", "CH4", "NH3", "HF", "C2H2", "CH2O", "CO", "N2", "C2H4", "CO2"],
        id_eval=["H2", "LiH", "H2O", "CH4", "NH3", "HF", "C2H2", "CH2O", "CO", "N2", "C2H4", "CO2"],
        ood_eval=["CH4O", "H2CO", "HCOOH", "O3", "CH3F", "CH3Cl", "H2S", "PH3"],
    ),
    "qc26_split_b": DatasetProtocol(
        name="qc26_split_b",
        description=(
            "Low-cost size-transfer protocol: train on six foundational small molecules and evaluate OOD transfer "
            "to larger or more correlated small organics without mixing active-space variants into the main comparison."
        ),
        train=["H2", "LiH", "H2O", "CH4", "NH3", "HF"],
        id_eval=["H2", "LiH", "H2O", "CH4", "NH3", "HF"],
        ood_eval=["C2H2", "CH2O", "CO", "N2", "C2H4", "CO2", "CH4O", "H2CO"],
    ),
    "qc26_split_c": DatasetProtocol(
        name="qc26_split_c",
        description=(
            "Cross-chemistry functional-group holdout: train on six compact unsaturated/carbonyl molecules and evaluate "
            "OOD transfer to alcohol, acid, ozone, halides, and third-row hydrides."
        ),
        train=["C2H2", "CH2O", "CO", "N2", "C2H4", "CO2"],
        id_eval=["C2H2", "CH2O", "CO", "N2", "C2H4", "CO2"],
        ood_eval=["CH4O", "H2CO", "HCOOH", "O3", "CH3F", "CH3Cl", "H2S", "PH3"],
    ),
}


def get_protocol(name: str) -> DatasetProtocol:
    key = name.strip()
    if key not in PROTOCOLS:
        raise KeyError(f"Unknown protocol '{name}'. Available: {', '.join(sorted(PROTOCOLS))}")
    protocol = PROTOCOLS[key]
    return DatasetProtocol(
        name=protocol.name,
        description=protocol.description,
        train=dedupe_molecules(protocol.train),
        id_eval=dedupe_molecules(protocol.id_eval),
        ood_eval=dedupe_molecules(protocol.ood_eval),
    )


def get_protocols(names: Sequence[str] | None = None) -> List[DatasetProtocol]:
    if not names:
        return [get_protocol(name) for name in sorted(PROTOCOLS)]
    resolved: List[DatasetProtocol] = []
    for name in names:
        if name == "all":
            resolved.extend(get_protocol(protocol_name) for protocol_name in sorted(PROTOCOLS))
        else:
            resolved.append(get_protocol(name))
    # de-duplicate in case caller mixes explicit names with "all"
    unique: Dict[str, DatasetProtocol] = {}
    for protocol in resolved:
        unique[protocol.name] = protocol
    return list(unique.values())


def protocol_summary(names: Sequence[str] | None, traj_dir: str | Path) -> Dict[str, Dict[str, object]]:
    summary: Dict[str, Dict[str, object]] = {}
    for protocol in get_protocols(names):
        validation = validate_protocol(protocol, traj_dir)
        summary[protocol.name] = {
            **protocol.as_dict(),
            **validation,
        }
    return summary
