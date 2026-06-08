#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from benchmark.dataset_splits import canonicalize_molecule_name, strip_trajectory_suffix

Record = Dict[str, object]


def split_flat_trajectories(records: List[Record]) -> List[List[Record]]:
    """Split a flat ADAPT/BC step list into trajectories at step counter resets."""
    if not records:
        return []
    segments: List[List[Record]] = []
    current: List[Record] = []
    prev_step = None
    for record in records:
        try:
            step = int(record.get("step", 0))
        except Exception:
            step = 0
        if current and prev_step is not None and step <= prev_step:
            segments.append(current)
            current = []
        current.append(record)
        prev_step = step
    if current:
        segments.append(current)
    return [seg for seg in segments if seg]


def _trajectory_score(segment: List[Record], reference_energy: float) -> Dict[str, float]:
    final_energy = float(segment[-1].get("energy", 0.0))
    initial_energy = float(segment[0].get("energy", final_energy))
    final_error_mha = round(abs(final_energy - float(reference_energy)) * 1000.0, 12)
    initial_error_mha = round(abs(initial_energy - float(reference_energy)) * 1000.0, 12)
    total_improvement = round(initial_energy - final_energy, 12)
    return {
        "final_energy": final_energy,
        "initial_energy": initial_energy,
        "final_error_mha": final_error_mha,
        "initial_error_mha": initial_error_mha,
        "total_improvement": total_improvement,
        "length": float(len(segment)),
    }


def curate_records(
    records: List[Record],
    mol: str,
    reference_energy: float,
    topk_per_mol: int = 5,
) -> Tuple[List[Record], Dict[str, object]]:
    """Keep the top-k lowest-final-error trajectories and annotate retained steps."""
    mol = canonicalize_molecule_name(mol)
    segments = split_flat_trajectories(records)
    scored = []
    for idx, segment in enumerate(segments):
        if not segment:
            continue
        score = _trajectory_score(segment, reference_energy)
        score["trajectory_id"] = idx
        scored.append((score, segment))

    scored.sort(key=lambda item: (item[0]["final_error_mha"], item[0]["length"], -item[0]["total_improvement"]))
    kept = scored[: max(0, int(topk_per_mol))]

    curated: List[Record] = []
    for rank, (score, segment) in enumerate(kept):
        for local_step, step in enumerate(segment):
            annotated = dict(step)
            annotated["mol"] = mol
            annotated["trajectory_id"] = int(score["trajectory_id"])
            annotated["trajectory_rank"] = rank
            annotated["trajectory_local_step"] = local_step
            annotated["reference_energy"] = float(reference_energy)
            annotated["final_error_mha"] = float(score["final_error_mha"])
            annotated["initial_error_mha"] = float(score["initial_error_mha"])
            annotated["curation_source"] = "offline_expert"
            curated.append(annotated)

    summary: Dict[str, object] = {
        "mol": mol,
        "reference_energy": float(reference_energy),
        "num_records_input": len(records),
        "num_trajectories_input": len(scored),
        "num_trajectories_kept": len(kept),
        "num_records_output": len(curated),
        "best_final_error_mha": float(kept[0][0]["final_error_mha"]) if kept else None,
        "worst_kept_final_error_mha": float(kept[-1][0]["final_error_mha"]) if kept else None,
    }
    return curated, summary


def _read_json(path: Path) -> List[Record]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON in {path}")
    return data


def _write_summary_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def curate_directory(input_dir: str | Path, out_dir: str | Path, topk_per_mol: int = 5) -> List[Dict[str, object]]:
    from benchmark.reference_energies import get_reference_energy

    input_path = Path(input_dir)
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_path / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_path.glob("*_adapt.json")) or sorted(input_path.glob("*_bc.json"))
    summaries: List[Dict[str, object]] = []
    for file_path in files:
        mol = strip_trajectory_suffix(file_path.name)
        records = _read_json(file_path)
        ref = get_reference_energy(mol)
        curated, summary = curate_records(records, mol=mol, reference_energy=ref, topk_per_mol=topk_per_mol)
        out_file = output_path / f"{mol}_adapt.json"
        out_file.write_text(json.dumps(curated, indent=2, sort_keys=True) + "\n")
        summary["input_file"] = str(file_path)
        summary["output_file"] = str(out_file)
        summaries.append(summary)

    _write_summary_csv(metadata_dir / "summary.csv", summaries)
    (metadata_dir / "summary.json").write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curate offline expert ADAPT trajectories for generic BC pretraining")
    parser.add_argument("--input_dir", default=str(SRC / "data" / "trajectories_adapt"))
    parser.add_argument("--out_dir", default=str(SRC / "data" / "trajectories_curated" / "curated_train"))
    parser.add_argument("--topk_per_mol", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = curate_directory(args.input_dir, args.out_dir, topk_per_mol=args.topk_per_mol)
    print(json.dumps({"num_molecules": len(summaries), "summaries": summaries}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
