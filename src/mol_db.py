"""Canonical molecule database - single source of truth for all components."""
# Coordinate values are passed to PennyLane's legacy molecular_hamiltonian
# interface as atomic units (Bohr). ae=active electrons, ao=active orbitals.
MOL_DB = {'H2': {'symbols': ['H', 'H'], 'coords': [[0, 0, -0.37], [0, 0, 0.37]], 'ae': 2, 'ao': 2}, 'LiH': {'symbols': ['Li', 'H'], 'coords': [[0, 0, -0.8], [0, 0, 0.8]], 'ae': 2, 'ao': 4}, 'H2O': {'symbols': ['O', 'H', 'H'], 'coords': [[0, 0, 0.12], [0.76, 0, -0.47], [-0.76, 0, -0.47]], 'ae': 4, 'ao': 4}, 'CH4': {'symbols': ['C', 'H', 'H', 'H', 'H'], 'coords': [[0, 0, 0], [0.63, 0.63, 0.63], [0.63, -0.63, -0.63], [-0.63, 0.63, -0.63], [-0.63, -0.63, 0.63]], 'ae': 4, 'ao': 4}, 'NH3': {'symbols': ['N', 'H', 'H', 'H'], 'coords': [[0, 0, 0.12], [0, 0.94, -0.28], [0.81, -0.47, -0.28], [-0.81, -0.47, -0.28]], 'ae': 4, 'ao': 4}, 'HF': {'symbols': ['H', 'F'], 'coords': [[0, 0, -0.45], [0, 0, 0.45]], 'ae': 4, 'ao': 3}, 'C2H2': {'symbols': ['C', 'C', 'H', 'H'], 'coords': [[0, 0, 0.6], [0, 0, -0.6], [0, 0, 1.24], [0, 0, -1.24]], 'ae': 6, 'ao': 6}, 'CH2O': {'symbols': ['C', 'O', 'H', 'H'], 'coords': [[0, 0, 0], [0, 0, 1.2], [0.94, 0, -0.49], [-0.94, 0, -0.49]], 'ae': 6, 'ao': 6}, 'CO': {'symbols': ['C', 'O'], 'coords': [[0, 0, -0.65], [0, 0, 0.65]], 'ae': 6, 'ao': 6}, 'N2': {'symbols': ['N', 'N'], 'coords': [[0, 0, -0.55], [0, 0, 0.55]], 'ae': 6, 'ao': 6}, 'C2H4': {'symbols': ['C', 'C', 'H', 'H', 'H', 'H'], 'coords': [[0, 0, 0.67], [0, 0, -0.67], [0.92, 0, 1.23], [-0.92, 0, 1.23], [0.92, 0, -1.23], [-0.92, 0, -1.23]], 'ae': 6, 'ao': 7}, 'CO2': {'symbols': ['C', 'O', 'O'], 'coords': [[0, 0, 0], [0, 0, 1.16], [0, 0, -1.16]], 'ae': 6, 'ao': 7}, 'CH4O': {'symbols': ['C', 'O', 'H', 'H', 'H', 'H'], 'coords': [[0, 0, 0], [0, 0, 1.43], [1.03, 0, -0.42], [-0.51, 0.89, -0.42], [-0.51, -0.89, -0.42], [0, 0, -0.75]], 'ae': 6, 'ao': 7}, 'C2H6': {'symbols': ['C', 'C', 'H', 'H', 'H', 'H', 'H', 'H'], 'coords': [[0, 0, 0.76], [0, 0, -0.76], [0.89, 0, 1.19], [-0.89, 0, 1.19], [0, 1.02, 0.76], [-0.89, 0, -1.19], [0.89, 0, -1.19], [0, -1.02, -0.76]], 'ae': 6, 'ao': 7}, 'CH3OH': {'symbols': ['C', 'O', 'H', 'H', 'H', 'H'], 'coords': [[0, 0, 0], [0, 0, 1.43], [1.03, 0, -0.42], [-0.51, 0.89, -0.42], [-0.51, -0.89, -0.42], [0, 0, -0.75]], 'ae': 6, 'ao': 7}, 'O3': {'symbols': ['O', 'O', 'O'], 'coords': [[0, 0, 0], [1.089, 0, -0.67], [-1.089, 0, -0.67]], 'ae': 6, 'ao': 6}, 'CH3F': {'symbols': ['C', 'F', 'H', 'H', 'H'], 'coords': [[0, 0, 0], [0, 0, 1.383], [1.028, 0, -0.376], [-0.514, 0.89, -0.376], [-0.514, -0.89, -0.376]], 'ae': 4, 'ao': 4}, 'HCOOH': {'symbols': ['C', 'O', 'O', 'H', 'H'], 'coords': [[0, 0, 0], [0, 1.02, 0.62], [0, -1.106, 0.633], [0.92, 0.02, -0.43], [0, -1.04, -0.33]], 'ae': 6, 'ao': 6}, 'HCl': {'symbols': ['H', 'Cl'], 'coords': [[0, 0, 0], [0, 0, 1.275]], 'ae': 2, 'ao': 2}, 'H2S': {'symbols': ['S', 'H', 'H'], 'coords': [[0, 0, 0], [0.962, 0, 0.928], [-0.962, 0, 0.928]], 'ae': 4, 'ao': 4}, 'PH3': {'symbols': ['P', 'H', 'H', 'H'], 'coords': [[0, 0, 0], [1.193, 0, 0.77], [-0.597, 1.033, 0.77], [-0.597, -1.033, 0.77]], 'ae': 4, 'ao': 4}, 'CH3Cl': {'symbols': ['C', 'Cl', 'H', 'H', 'H'], 'coords': [[0, 0, 0], [0, 0, 1.778], [1.029, 0, -0.363], [-0.515, 0.891, -0.363], [-0.515, -0.891, -0.363]], 'ae': 4, 'ao': 4}, 'H2CO': {'symbols': ['C', 'O', 'H', 'H'], 'coords': [[0, 0, 0], [0, 0, 1.2], [0.94, 0, -0.49], [-0.94, 0, -0.49]], 'ae': 6, 'ao': 6}, 'C2H2_6e': {'symbols': ['C', 'C', 'H', 'H'], 'coords': [[0, 0, 0.6], [0, 0, -0.6], [0, 0, 1.24], [0, 0, -1.24]], 'ae': 6, 'ao': 6}, 'CH4_10e': {'symbols': ['C', 'H', 'H', 'H', 'H'], 'coords': [[0, 0, 0], [0.63, 0.63, 0.63], [0.63, -0.63, -0.63], [-0.63, 0.63, -0.63], [-0.63, -0.63, 0.63]], 'ae': 6, 'ao': 4}, 'H2O_10e': {'symbols': ['O', 'H', 'H'], 'coords': [[0, 0, 0.12], [0.76, 0, -0.47], [-0.76, 0, -0.47]], 'ae': 6, 'ao': 4}, 'HF_10e': {'symbols': ['H', 'F'], 'coords': [[0, 0, -0.45], [0, 0, 0.45]], 'ae': 6, 'ao': 4}}

MOLECULE_INFO = {'H2': (2, 2), 'LiH': (2, 4), 'H2O': (4, 4), 'CH4': (4, 4), 'NH3': (4, 4), 'HF': (4, 3), 'C2H2': (6, 6), 'CH2O': (6, 6), 'CO': (6, 6), 'N2': (6, 6), 'C2H4': (6, 7), 'CO2': (6, 7), 'CH4O': (6, 7), 'C2H6': (6, 7), 'CH3OH': (6, 7), 'O3': (6, 6), 'CH3F': (4, 4), 'HCOOH': (6, 6), 'HCl': (2, 2), 'H2S': (4, 4), 'PH3': (4, 4), 'CH3Cl': (4, 4), 'H2CO': (6, 6), 'C2H2_6e': (6, 6), 'CH4_10e': (6, 4), 'H2O_10e': (6, 4), 'HF_10e': (6, 4)}

# Reduced (4,4) active-space variants for tractable chemical-accuracy benchmarking
# (singles+doubles reaches FCI at modest operator budgets in these active spaces).
_REDUCED_MIN = ["C2H2", "CO", "N2", "CH2O", "C2H4", "CH4O", "C2H6", "CO2", "O3", "CH3F", "HCOOH", "HCl", "H2S", "PH3", "CH3Cl"]
for _m in _REDUCED_MIN:
    MOL_DB[f"{_m}_min"] = {**MOL_DB[_m], "ae": 4, "ao": 4}
    MOLECULE_INFO[f"{_m}_min"] = (4, 4)

# Stretched hydrogen chains: strong static correlation (perturbative/first-order
# operator screening breaks down here) -> regime to test learned vs heuristic.
HCHAIN_NAMES = set()
for _n, _ae in [(4,4),(6,6),(8,8)]:
    for _R, _tag in [(1.0,"eq"),(1.8,"mid"),(2.5,"str")]:
        _key = f"Hchain{_n}_{_tag}"
        MOL_DB[_key] = {"symbols": ["H"]*_n, "coords": [[0.0,0.0,_R*_i] for _i in range(_n)], "ae": _ae, "ao": _ae}
        MOLECULE_INFO[_key] = (_ae, _ae)
        HCHAIN_NAMES.add(_key)

import numpy as _np
from pennylane import qchem as _qchem

_PYSCF_ELEMENTS = {"Cl","S","P","Br","Si","Na","Mg","Al","K","Ca","Fe","Zn"}

def build_hamiltonian(name=None, symbols=None, coords=None, ae=None, ao=None):
    """Auto-select pyscf backend for elements the default backend lacks."""
    force_pyscf = bool(name) and str(name).startswith("qm9")
    if name is not None:
        e = MOL_DB[name]; symbols=e["symbols"]; coords=e["coords"]; ae=e["ae"]; ao=e["ao"]
    geom = _np.array(coords, dtype=float)
    kw = dict(active_electrons=ae, active_orbitals=ao, basis="sto-3g")
    if force_pyscf or any(s in _PYSCF_ELEMENTS for s in symbols):
        return _qchem.molecular_hamiltonian(symbols, geom, method="pyscf", **kw)
    try:
        return _qchem.molecular_hamiltonian(symbols, geom, **kw)
    except Exception:
        return _qchem.molecular_hamiltonian(symbols, geom, method="pyscf", **kw)


# ---- QM9 sampled molecules (registered as qm9_<name>, (4,4) active space, pyscf) ----
QM9_NAMES = set()
try:
    import json as _qm9json
    _qm9_data = _qm9json.load(open("/home/ucas/workspace/QC_base_graph/data/qm9/qm9_sample.json"))
    for _i, _e in enumerate(_qm9_data):
        _k = "qm9_" + _e["name"]
        MOL_DB[_k] = {"symbols": _e["symbols"], "coords": _e["coords"], "ae": 4, "ao": 4}
        MOLECULE_INFO[_k] = (4, 4)
        QM9_NAMES.add(_k)
        if True:
            _k6 = "qm9_" + _e["name"] + "_66"
            MOL_DB[_k6] = {"symbols": _e["symbols"], "coords": _e["coords"], "ae": 6, "ao": 6}
            MOLECULE_INFO[_k6] = (6, 6)
            QM9_NAMES.add(_k6)
        if _i < 10:
            _k8 = "qm9_" + _e["name"] + "_88"
            MOL_DB[_k8] = {"symbols": _e["symbols"], "coords": _e["coords"], "ae": 8, "ao": 8}
            MOLECULE_INFO[_k8] = (8, 8)
            QM9_NAMES.add(_k8)
except Exception as _qm9err:
    QM9_NAMES = set()
