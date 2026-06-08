from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from scipy.sparse.linalg import eigsh

from benchmark.dataset_splits import canonicalize_molecule_name
from mol_db import MOL_DB, build_hamiltonian

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = ROOT / "src" / "data" / "reference_energies.json"


def _compute_reference_energy_exact(molecule: str) -> float:
    mol = canonicalize_molecule_name(molecule)
    hamiltonian, n_qubits = build_hamiltonian(mol)
    sparse_h = hamiltonian.sparse_matrix(wire_order=range(n_qubits)).tocsr()
    try:
        vals = eigsh(sparse_h, k=1, which="SA", return_eigenvectors=False, tol=1e-9, maxiter=max(1000, sparse_h.shape[0] * 4))
        return float(np.real(vals[0]))
    except Exception:
        dense_h = sparse_h.toarray()
        vals = np.linalg.eigvalsh(dense_h)
        return float(np.real(vals[0]))


def _load_cache(cache_path: Path) -> Dict[str, float]:
    if not cache_path.exists():
        return {}
    data = json.loads(cache_path.read_text())
    return {canonicalize_molecule_name(k): float(v) for k, v in data.items()}


def _save_cache(cache_path: Path, cache: Dict[str, float]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = {k: cache[k] for k in sorted(cache)}
    cache_path.write_text(json.dumps(ordered, indent=2, sort_keys=True) + "\n")


def get_reference_energy(molecule: str, cache_path: str | Path = DEFAULT_CACHE_PATH) -> float:
    cache_file = Path(cache_path)
    mol = canonicalize_molecule_name(molecule)
    cache = _load_cache(cache_file)
    if mol not in cache:
        if mol not in MOL_DB:
            raise KeyError(f"Unknown molecule for reference energy: {molecule}")
        cache[mol] = _compute_reference_energy_exact(mol)
        _save_cache(cache_file, cache)
    return float(cache[mol])


def ensure_reference_energies(molecules: Iterable[str], cache_path: str | Path = DEFAULT_CACHE_PATH) -> Dict[str, float]:
    cache_file = Path(cache_path)
    cache = _load_cache(cache_file)
    updated = False
    for molecule in molecules:
        mol = canonicalize_molecule_name(molecule)
        if mol not in cache:
            if mol not in MOL_DB:
                raise KeyError(f"Unknown molecule for reference energy: {molecule}")
            cache[mol] = _compute_reference_energy_exact(mol)
            updated = True
    if updated:
        _save_cache(cache_file, cache)
    return {canonicalize_molecule_name(m): float(cache[canonicalize_molecule_name(m)]) for m in molecules}


def known_molecules() -> List[str]:
    return sorted(MOL_DB.keys())


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and cache exact/reference energies for benchmark molecules")
    parser.add_argument("--molecules", default="all", help="Comma-separated molecule names or 'all'")
    parser.add_argument("--cache_path", default=str(DEFAULT_CACHE_PATH))
    args = parser.parse_args()

    if args.molecules.strip().lower() == "all":
        molecules = known_molecules()
    else:
        molecules = [canonicalize_molecule_name(x) for x in args.molecules.split(",") if x.strip()]
    refs = ensure_reference_energies(molecules, cache_path=args.cache_path)
    print(json.dumps(refs, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
