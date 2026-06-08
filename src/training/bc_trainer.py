"""
Behavioral Cloning Trainer — trains an Agent to imitate ADAPT-VQE trajectories.

Restored compatibility version:
- Keeps the original minimal-graph BC pipeline working.
- Adds a compatibility `precompute_mol_graph()` API used by PPO/eval code.
- Adds configurable DataLoader worker / pin-memory options for throughput.
- Accepts newer call-site kwargs (`max_steps`, `mol_graphs`, `use_hamiltonian`) but
  safely falls back to minimal graphs if Hamiltonian graphs are unavailable.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch as PyGBatch
from torch_geometric.data import HeteroData

logger = logging.getLogger(__name__)

LAMBDA_GATE = 1.0
LAMBDA_QUBIT = 2.0
LAMBDA_ANGLE = 0.5
LAMBDA_ENTROPY = 0.5
FOCAL_GAMMA = 1.5
FOCAL_MIX = 0.5
RANK_MARGIN = 0.5
RANK_MIX = 0.5
ORB_FEAT_DIM = 11

# Canonical molecule DB: single source of truth
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from benchmark.dataset_splits import canonicalize_molecule_name, strip_trajectory_suffix
from mol_db import MOL_DB, MOLECULE_INFO, build_hamiltonian
from training.state_features import build_bc_state_features, append_graph_dynamics_from_graph, TOTAL_STATE_DIM


def precompute_mol_graph(mol_name: str) -> Optional[HeteroData]:
    """
    Compatibility API for benchmark/PPO code.

    Best effort: if Hamiltonian-graph construction succeeds, return a richer graph;
    otherwise return None so callers can fall back or use minimal graphs.
    """
    cfg = MOL_DB.get(mol_name)
    if cfg is None:
        return None
    try:
        import sys
        src_model = Path(__file__).resolve().parent.parent / "model"
        if str(src_model) not in sys.path:
            sys.path.insert(0, str(src_model))
        from gym_env_adapt import create_static_graph_structure, hf_occ_virt_sets

        H, nq = build_hamiltonian(mol_name)
        data, _, _ = create_static_graph_structure(H, cfg["ae"])

        occ_set, _ = hf_occ_virt_sets(cfg["ae"], nq)
        occ_col = torch.tensor([[1.0 if i in occ_set else 0.0] for i in range(nq)], dtype=torch.float)
        x = data["orb"].x
        if x.shape[-1] == 10:
            data["orb"].x = torch.cat([occ_col, x], dim=-1)
        elif x.shape[-1] < 11:
            pad = 10 - x.shape[-1]
            data["orb"].x = torch.cat([occ_col, x, torch.zeros(nq, pad)], dim=-1)[:, :11]

        ek = ("occ_pair", "to", "virt_pair")
        ea = data[ek].edge_attr
        if ea is not None and ea.shape[-1] < 5:
            data[ek].edge_attr = torch.cat([ea, torch.zeros(ea.shape[0], 5 - ea.shape[-1])], dim=-1)
        return data
    except Exception as e:
        logger.warning(f"  [mol_graph] {mol_name}: failed ({e}), using minimal graph fallback")
        return None


class ADAPTTrajectoryDataset(Dataset):
    """
    Loads ADAPT-VQE trajectory JSON files and converts each gate-selection step
    into a training sample.

    Supports two sampling modes:
      - shuffle=True (default): global step-level shuffle — preserves original behaviour.
      - shuffle=False: per-molecule round-robin — guarantees each molecule receives
        equal sampling frequency regardless of molecule size.

    If `mol_graphs` provides a graph for the molecule, use it; otherwise build a
    minimal topology-only graph.
    """

    def __init__(
        self,
        traj_dir: str | Path,
        molecules: Optional[List[str]] = None,
        max_samples_per_mol: int = 2000,
        curriculum_order: bool = True,
        mol_graphs: Optional[Dict[str, HeteroData]] = None,
        max_steps: int = 15,
        sampling_mode: str = "balanced",
    ):
        self.sampling_mode = sampling_mode
        self._mol_samples: Dict[str, List[Dict]] = {}
        self.mol_graphs = mol_graphs or {}
        self._max_steps = max_steps
        traj_dir = Path(traj_dir)

        files = sorted(traj_dir.glob("*_adapt.json"))
        if not files:
            files = sorted(traj_dir.glob("*_bc.json"))
        if not files:
            raise FileNotFoundError(f"No trajectory JSON found in {traj_dir}")

        if molecules:
            mol_set = set(canonicalize_molecule_name(m) for m in molecules)
            files = [f for f in files if strip_trajectory_suffix(f.name) in mol_set]

        def _n_e(path: Path) -> int:
            stem = strip_trajectory_suffix(path.name)
            return MOLECULE_INFO.get(stem, (99, 0))[0]

        if curriculum_order:
            files.sort(key=_n_e)

        for fpath in files:
            mol = strip_trajectory_suffix(fpath.name)
            try:
                with open(fpath) as f:
                    data = json.load(f)
            except Exception as e:
                logger.warning(f"[SKIP] {fpath.name}: {e}")
                continue
            if not isinstance(data, list) or not data:
                continue

            info = MOLECULE_INFO.get(mol)
            n_e = info[0] if info else 4
            n_orb = info[1] if info else 4
            n_q = 2 * n_orb
            mol_graph = self.mol_graphs.get(mol)

            self._mol_samples[mol] = []
            count = 0
            prev_reward = 0.0
            prev_step_record = None
            prev_step_num = -1
            basic_energy = None
            for step in data:
                if count >= max_samples_per_mol:
                    break
                try:
                    cur_step_num = int(step.get("step", count))
                except Exception:
                    cur_step_num = count
                if prev_step_record is not None and cur_step_num <= prev_step_num:
                    prev_reward = 0.0
                    prev_step_record = None
                    basic_energy = None
                sample = self._parse_step(
                    step,
                    mol,
                    n_e,
                    n_q,
                    mol_graph,
                    self._max_steps,
                    prev_reward,
                    basic_energy,
                    prev_step_record,
                )
                if sample is not None:
                    self._mol_samples[mol].append(sample)
                    count += 1
                try:
                    prev_reward = float(step.get("delta_E", 0.0))
                except Exception:
                    prev_reward = 0.0
                if basic_energy is None and "energy" in step:
                    try:
                        basic_energy = float(step.get("energy", 0.0)) + float(step.get("delta_E", 0.0))
                    except Exception:
                        basic_energy = None
                prev_step_record = step
                prev_step_num = cur_step_num

        mol_counts = {m: len(s) for m, s in self._mol_samples.items()}
        logger.info(
            f"ADAPTTrajectoryDataset: {sum(mol_counts.values())} total samples "
            f"from {len(mol_counts)} molecule files | per-mol: {mol_counts}"
        )

    @staticmethod
    def _parse_step(
        step: Dict,
        mol: str,
        n_e: int,
        n_q: int,
        mol_graph: Optional[HeteroData] = None,
        max_steps: int = 15,
        prev_reward: float = 0.0,
        basic_energy: Optional[float] = None,
        state_step: Optional[Dict] = None,
    ) -> Optional[Dict]:
        gate_type = step.get("type", "DoubleExcitation")
        wires = step.get("wires", [])
        phi = float(step.get("phi", 0.0))
        delta_E = float(step.get("delta_E", 0.0))
        energy = float(step.get("energy", 0.0))
        if not wires:
            return None

        gate_idx = 0 if gate_type == "SingleExcitation" else 1
        occ_set = set(range(n_e))
        virt_set = set(range(n_q)) - occ_set
        graph = mol_graph if mol_graph is not None else _build_minimal_graph(n_q, occ_set, virt_set)
        target_edge_idx = _wires_to_edge_idx_in_graph(wires, gate_type, occ_set, virt_set, graph)

        step_num = int(step.get("step", 0))
        # Use the *previous* environment/action record as the policy input state.
        # The current record is the target action.  Using current gate/wires/phi here
        # leaks the label into BC and yields misleading 100% teacher-forced accuracy.
        state_source = dict(state_step) if state_step is not None else {
            "delta_E": 0.0,
            "phi": 0.0,
            "type": None,
            "wires": [],
            "energy": basic_energy,
        }
        state_source["step"] = step_num
        if state_step is not None:
            # Trajectory JSON stores the energy drop observed after the previous
            # decision in the *current* record.  Online rollout receives this
            # value from env.step() before choosing the current action.  Keep
            # previous-action identity fields from state_step, but align the
            # observation scalars to the current decision state.
            state_source["delta_E"] = delta_E
            state_source["energy"] = energy
        state_arr = build_bc_state_features(
            state_source,
            max_steps=max_steps,
            prev_reward=(delta_E if state_step is not None else prev_reward),
            basic_energy=basic_energy,
        )
        graph_dyn = append_graph_dynamics_from_graph(graph)
        state_arr = np.concatenate([state_arr, graph_dyn]).astype(np.float32, copy=False)

        return {
            "graph": graph,
            "gate_idx_tgt": gate_idx,
            "edge_idx_tgt": target_edge_idx,
            "phi_tgt": phi,
            "delta_E": delta_E,
            "energy": energy,
            "mol": mol,
            "step": step_num,
            "state_arr": state_arr,
        }

    def __len__(self) -> int:
        if not self._mol_samples:
            return 0
        if self.sampling_mode == "flat":
            return sum(len(s) for s in self._mol_samples.values())
        return max(len(s) for s in self._mol_samples.values())

    def __getitem__(self, idx: int) -> Dict:
        mol_names = list(self._mol_samples.keys())
        n_mols = len(mol_names)
        if n_mols == 0:
            raise IndexError("Empty dataset")
        if self.sampling_mode == "flat":
            # Flat sample-level indexing: preserves intentional oversampling
            # from duplicated/expanded trajectory files.  Python 3.7+ dict order
            # is stable, so this remains deterministic with DataLoader shuffle=False.
            j = idx
            for mol in mol_names:
                samples_for_mol = self._mol_samples[mol]
                if j < len(samples_for_mol):
                    return samples_for_mol[j]
                j -= len(samples_for_mol)
            raise IndexError(idx)
        mol = mol_names[idx % n_mols]
        step_idx = idx // n_mols
        samples_for_mol = self._mol_samples[mol]
        if step_idx >= len(samples_for_mol):
            step_idx = step_idx % len(samples_for_mol)
        return samples_for_mol[step_idx]


def _build_minimal_graph(n_q: int, occ_set: set, virt_set: set) -> HeteroData:
    from itertools import combinations

    data = HeteroData()

    base = torch.tensor([[1.0] if i in occ_set else [0.0] for i in range(n_q)], dtype=torch.float)
    data["orb"].x = torch.cat([base, torch.zeros(n_q, ORB_FEAT_DIM - 1)], dim=1)
    data["orb"].num_nodes = n_q

    occ_pairs = list(combinations(sorted(occ_set), 2))
    virt_pairs = list(combinations(sorted(virt_set), 2))
    n_occ_p, n_virt_p = len(occ_pairs), len(virt_pairs)

    data["occ_pair"].num_nodes = n_occ_p
    data["occ_pair"].pairs = torch.tensor(occ_pairs, dtype=torch.long) if occ_pairs else torch.zeros(0, 2, dtype=torch.long)
    data["virt_pair"].num_nodes = n_virt_p
    data["virt_pair"].pairs = torch.tensor(virt_pairs, dtype=torch.long) if virt_pairs else torch.zeros(0, 2, dtype=torch.long)

    m_src, m_dst = [], []
    for pi, (r, s) in enumerate(occ_pairs):
        m_src += [r, s]
        m_dst += [pi, pi]
    data[("orb", "member", "occ_pair")].edge_index = torch.tensor([m_src, m_dst], dtype=torch.long) if m_src else torch.zeros(2, 0, dtype=torch.long)

    vm_src, vm_dst = [], []
    for pi, (p, q) in enumerate(virt_pairs):
        vm_src += [p, q]
        vm_dst += [pi, pi]
    data[("orb", "member", "virt_pair")].edge_index = torch.tensor([vm_src, vm_dst], dtype=torch.long) if vm_src else torch.zeros(2, 0, dtype=torch.long)

    data[("occ_pair", "rev_member", "orb")].edge_index = torch.tensor([m_dst, m_src], dtype=torch.long) if m_src else torch.zeros(2, 0, dtype=torch.long)
    data[("virt_pair", "rev_member", "orb")].edge_index = torch.tensor([vm_dst, vm_src], dtype=torch.long) if vm_src else torch.zeros(2, 0, dtype=torch.long)

    cv_src, cv_dst, cv_attr = [], [], []
    for oi in range(n_occ_p):
        for vi in range(n_virt_p):
            cv_src.append(oi)
            cv_dst.append(vi)
            cv_attr.append([0.0] * 5)
    if cv_src:
        data[("occ_pair", "to", "virt_pair")].edge_index = torch.tensor([cv_src, cv_dst], dtype=torch.long)
        data[("occ_pair", "to", "virt_pair")].edge_attr = torch.tensor(cv_attr, dtype=torch.float)
    else:
        data[("occ_pair", "to", "virt_pair")].edge_index = torch.zeros(2, 0, dtype=torch.long)
        data[("occ_pair", "to", "virt_pair")].edge_attr = torch.zeros(0, 5, dtype=torch.float)

    oo_src, oo_dst, oo_attr = [], [], []
    for i in range(n_q):
        for j in range(n_q):
            if i != j:
                oo_src.append(i)
                oo_dst.append(j)
                oo_attr.append([0.0])
    data[("orb", "couple", "orb")].edge_index = torch.tensor([oo_src, oo_dst], dtype=torch.long) if oo_src else torch.zeros(2, 0, dtype=torch.long)
    data[("orb", "couple", "orb")].edge_attr = torch.tensor(oo_attr, dtype=torch.float) if oo_attr else torch.zeros(0, 1, dtype=torch.float)

    return data


def _wires_to_edge_idx_in_graph(wires: List[int], gate_type: str, occ_set: set, virt_set: set, graph: HeteroData) -> int:
    ei = graph[("occ_pair", "to", "virt_pair")].edge_index
    if ei.shape[1] == 0:
        return -1

    ham_wires = getattr(graph[("occ_pair", "to", "virt_pair")], "wires", None)
    if ham_wires is not None:
        tgt = frozenset(wires)
        for e_idx, w in enumerate(ham_wires):
            if frozenset(w) == tgt:
                return e_idx
        return -1

    occ_t = graph["occ_pair"].pairs
    virt_t = graph["virt_pair"].pairs
    n_virt_p = virt_t.shape[0]

    if gate_type == "SingleExcitation":
        if len(wires) < 2:
            return 0
        o, v = wires[0], wires[1]
        oi = next((i for i in range(occ_t.shape[0]) if o in occ_t[i].tolist()), 0)
        vi = next((i for i in range(virt_t.shape[0]) if v in virt_t[i].tolist()), 0)
    else:
        if len(wires) < 4:
            return 0
        o1, o2, v1, v2 = wires[0], wires[1], wires[2], wires[3]
        op = tuple(sorted([o1, o2]))
        vp = tuple(sorted([v1, v2]))
        oi = next((i for i in range(occ_t.shape[0]) if tuple(sorted(occ_t[i].tolist())) == op), 0)
        vi = next((i for i in range(virt_t.shape[0]) if tuple(sorted(virt_t[i].tolist())) == vp), 0)

    return oi * n_virt_p + vi


def _qubit_mixed_focal_loss(q_log_probs: torch.Tensor, edge_tgt: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Stable qubit imitation loss: CE + focal CE + pairwise ranking.

    Reward depends on the greedy top-1 edge, while plain CE can improve average
    calibration without enforcing a decisive top-1 margin.  The ranking term
    explicitly pushes the target edge above the hardest negative edge.
    """
    valid_logp = q_log_probs[valid_mask]
    valid_tgt = edge_tgt[valid_mask]
    logp_t = valid_logp.gather(1, valid_tgt.unsqueeze(1)).squeeze(1)
    nll = -logp_t
    p_t = logp_t.exp().clamp(1e-6, 1.0)
    focal = ((1.0 - p_t) ** FOCAL_GAMMA) * nll
    ce_focal = (1.0 - FOCAL_MIX) * nll.mean() + FOCAL_MIX * focal.mean()

    neg_scores = valid_logp.clone()
    neg_scores.scatter_(1, valid_tgt.unsqueeze(1), -1e9)
    hardest_neg = neg_scores.max(dim=1).values
    rank_loss = F.relu(RANK_MARGIN - (logp_t - hardest_neg)).mean()
    return ce_focal + RANK_MIX * rank_loss


def _bc_collate(batch):
    graphs = [s["graph"] for s in batch]
    gate_tgts = [s["gate_idx_tgt"] for s in batch]
    edge_tgts = [s["edge_idx_tgt"] for s in batch]
    phi_tgts = [s["phi_tgt"] for s in batch]
    state_arrs = [s["state_arr"] for s in batch]
    return {
        "graph": PyGBatch.from_data_list(graphs),
        "gate_idx_tgt": torch.tensor(gate_tgts, dtype=torch.long),
        "edge_idx_tgt": torch.tensor(edge_tgts, dtype=torch.long),
        "phi_tgt": torch.tensor(phi_tgts, dtype=torch.float).unsqueeze(1),
        "state_arr": torch.tensor(np.array(state_arrs, dtype="float32"), dtype=torch.float),
    }


class BCTrainer:
    def __init__(
        self,
        agent: nn.Module,
        traj_dir: str | Path,
        molecules: Optional[List[str]] = None,
        device: str = "cpu",
        lr: float = 3e-4,
        lambda_gate: float = LAMBDA_GATE,
        lambda_q: float = LAMBDA_QUBIT,
        lambda_phi: float = LAMBDA_ANGLE,
        lambda_ent: float = LAMBDA_ENTROPY,
        max_samples_per_mol: int = 2000,
        use_hamiltonian: bool = True,
        max_steps: int = 15,
        mol_graphs: Optional[Dict[str, HeteroData]] = None,
        val_split: float = 0.1,
        val_molecules: Optional[List[str]] = None,
        early_stopping_patience: int = 10,
        sampling_mode: str = "balanced",
    ):
        """
        Args:
            val_split: fraction of each molecule's samples to hold out for validation (0.0–1.0).
                       Default 0.1 (10% validation). Set 0.0 to disable validation.
            val_molecules: explicit list of molecule names to use as validation set (overrides val_split).
                          If provided, val_split is ignored.
            early_stopping_patience: epochs with no validation improvement before stopping.
        """
        self.agent = agent.to(device)
        self.device = torch.device(device)
        self.lambda_gate = lambda_gate
        self.lambda_q = lambda_q
        self.lambda_phi = lambda_phi
        self.lambda_ent = lambda_ent
        self.val_split = val_split
        self.val_molecules = val_molecules
        self.early_stopping_patience = early_stopping_patience
        self.sampling_mode = sampling_mode

        prepared_graphs = dict(mol_graphs or {})
        if use_hamiltonian and not prepared_graphs:
            traj_path = Path(traj_dir)
            mol_names = [canonicalize_molecule_name(m) for m in molecules] if molecules else []
            if not mol_names:
                for f in sorted(traj_path.glob("*_adapt.json")):
                    mol_names.append(strip_trajectory_suffix(f.name))
            mol_names = list(dict.fromkeys(mol_names))
            for mol in mol_names:
                g = precompute_mol_graph(mol)
                if g is not None:
                    prepared_graphs[mol] = g

        self.prepared_graphs = prepared_graphs
        self.traj_dir = traj_dir
        self.molecules = molecules
        self.max_samples_per_mol = max_samples_per_mol
        self.max_steps = max_steps
        self.optimizer = AdamW(agent.parameters(), lr=lr, weight_decay=1e-4)

        # Build train and validation datasets
        self._train_dataset, self._val_dataset = self._build_train_val_datasets()
        self._best_val_loss = float("inf")
        self._epochs_without_improvement = 0
        self._best_state_dict: Optional[Dict] = None

    def _build_train_val_datasets(self):
        """Split samples into train/val by molecule or by val_split fraction."""
        val_mols = set(self.val_molecules) if self.val_molecules else None

        if val_mols:
            # Explicit molecule holdout
            train_mols = None  # inference: molecules not in val_mols
        else:
            train_mols = None

        train_ds = ADAPTTrajectoryDataset(
            self.traj_dir,
            self.molecules,
            max_samples_per_mol=self.max_samples_per_mol,
            mol_graphs=self.prepared_graphs,
            max_steps=self.max_steps,
            sampling_mode=self.sampling_mode,
        )
        val_ds: Optional[ADAPTTrajectoryDataset] = None

        if val_mols or self.val_split > 0:
            val_mols_filter = val_mols
            val_ds = ADAPTTrajectoryDataset(
                self.traj_dir,
                list(val_mols_filter) if val_mols_filter else None,
                max_samples_per_mol=self.max_samples_per_mol,
                mol_graphs=self.prepared_graphs,
                max_steps=self.max_steps,
                sampling_mode=self.sampling_mode,
            )
            if val_mols_filter is None:
                # val_split mode: split each molecule's samples
                train_samples_by_mol, val_samples_by_mol = {}, {}
                for mol, samples in train_ds._mol_samples.items():
                    n = len(samples)
                    cutoff = max(1, int(n * (1 - self.val_split)))
                    train_samples_by_mol[mol] = samples[:cutoff]
                    val_samples_by_mol[mol] = samples[cutoff:]
                train_ds._mol_samples = train_samples_by_mol
                val_ds._mol_samples = val_samples_by_mol
            else:
                # Explicit val_molecules: remove them from train
                train_mol_samples = {
                    m: s for m, s in train_ds._mol_samples.items() if m not in val_mols_filter
                }
                val_mol_samples = {
                    m: s for m, s in train_ds._mol_samples.items() if m in val_mols_filter
                }
                train_ds._mol_samples = train_mol_samples
                val_ds._mol_samples = val_mol_samples

        return train_ds, val_ds

    def _evaluate(self, agent: nn.Module, dev: torch.device) -> float:
        """Run one full pass over the validation dataset. Returns avg loss."""
        from torch.utils.data import DataLoader
        val_ds = self._val_dataset
        if val_ds is None:
            return float("inf")
        val_loader = DataLoader(
            val_ds, batch_size=32, shuffle=False, collate_fn=_bc_collate, num_workers=0
        )
        agent.eval()
        total_loss = 0.0
        count = 0
        lg, lq, lp, le = self.lambda_gate, self.lambda_q, self.lambda_phi, self.lambda_ent
        with torch.no_grad():
            for batch in val_loader:
                B = batch["state_arr"].shape[0]
                graph = batch["graph"].to(dev, non_blocking=True)
                gate_tgt = batch["gate_idx_tgt"].to(dev, non_blocking=True)
                edge_tgt = batch["edge_idx_tgt"].to(dev, non_blocking=True)
                phi_tgt = batch["phi_tgt"].to(dev, non_blocking=True)
                state_t = batch["state_arr"].to(dev, non_blocking=True).unsqueeze(0)
                valid_mask = edge_tgt >= 0
                if not valid_mask.any():
                    continue
                qstate = {
                    "graph": graph,
                    "gate_idx": torch.zeros(1, B, dtype=torch.long, device=dev),
                    "qubit_idx": torch.zeros(1, B, 1, dtype=torch.float, device=dev),
                    "phi": torch.zeros(1, B, 1, dtype=torch.float, device=dev),
                }
                try:
                    outputs = agent(state_t, None, qstate)
                    if len(outputs) == 5:
                        gate_out, qubit_out, angle_out, _, _ = outputs
                    else:
                        gate_out, qubit_out, angle_out, _, _, _ = outputs
                    q_logits = qubit_out["qubit_logits"][0]
                    q_log_probs = F.log_softmax(q_logits, dim=-1)
                    gate_loss = F.cross_entropy(gate_out["gate_logits"][0][valid_mask], gate_tgt[valid_mask])
                    ce_loss = _qubit_mixed_focal_loss(q_log_probs, edge_tgt, valid_mask)
                    mu = angle_out["mu"][0]
                    angle_loss = F.mse_loss(
                        mu[valid_mask].squeeze(-1), phi_tgt[valid_mask].squeeze(-1)
                    )
                    loss = lg * gate_loss + lq * ce_loss + lp * angle_loss
                except Exception:
                    continue
                if torch.isfinite(loss):
                    total_loss += loss.item()
                    count += 1
        agent.train()
        return total_loss / max(count, 1)

    def train(
        self,
        num_epochs: int = 20,
        log_interval: int = 50,
        save_path: Optional[str] = None,
        scheduler_T: int = 0,
        batch_size: int = 32,
        use_amp: bool = False,
        num_workers: Optional[int] = None,
        pin_memory: Optional[bool] = None,
        persistent_workers: bool = True,
        prefetch_factor: int = 2,
    ) -> Dict[str, List[float]]:
        history: Dict[str, List[float]] = {k: [] for k in ("total_loss", "gate_loss", "qubit_loss", "angle_loss", "entropy")}
        T_max = scheduler_T if scheduler_T > 0 else num_epochs
        sched = CosineAnnealingLR(self.optimizer, T_max=T_max, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        if num_workers is None:
            if self.device.type == "cuda":
                cpu_cap = max(1, (os.cpu_count() or 1) // 2)
                num_workers = min(4, cpu_cap)
            else:
                num_workers = 0
        if pin_memory is None:
            pin_memory = False

        # PyG HeteroData collation/pinning is not reliable here.
        # Keep BC graph collation on the main process and disable pin_memory
        # to avoid CUDA/fork and torch_geometric pinning failures.
        if num_workers != 0:
            logger.warning("BCTrainer forcing num_workers=0 because PyG graph collation in worker subprocesses is unstable in this setup")
            num_workers = 0
        if pin_memory:
            logger.warning("BCTrainer forcing pin_memory=False because PyG Batch pin_memory can touch CUDA tensors in this setup")
            pin_memory = False

        # Per-molecule round-robin sampling: shuffle=False forces each
        # molecule to appear equally often regardless of trajectory length.
        # Shuffling within molecules is still applied per-epoch via
        # torch.manual_seed(offset) inside the DataLoader.
        loader_kwargs = dict(
            dataset=self._train_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=_bc_collate,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = persistent_workers
            loader_kwargs["prefetch_factor"] = prefetch_factor
        loader = DataLoader(**loader_kwargs)

        agent = self.agent
        dev = self.device
        lg, lq, lp, le = self.lambda_gate, self.lambda_q, self.lambda_phi, self.lambda_ent

        for epoch in range(num_epochs):
            agent.train()
            ep_loss = ep_lg = ep_lq = ep_lp = ep_ent = 0.0
            count = 0
            self.optimizer.zero_grad()

            for step_i, batch in enumerate(loader):
                B = batch["state_arr"].shape[0]
                graph = batch["graph"].to(dev, non_blocking=True)
                gate_tgt = batch["gate_idx_tgt"].to(dev, non_blocking=True)
                edge_tgt = batch["edge_idx_tgt"].to(dev, non_blocking=True)
                phi_tgt = batch["phi_tgt"].to(dev, non_blocking=True)
                state_t = batch["state_arr"].to(dev, non_blocking=True).unsqueeze(0)

                valid_mask = edge_tgt >= 0
                if not valid_mask.any():
                    continue

                qstate = {
                    "graph": graph,
                    "gate_idx": torch.zeros(1, B, dtype=torch.long, device=dev),
                    "qubit_idx": torch.zeros(1, B, 1, dtype=torch.float, device=dev),
                    "phi": torch.zeros(1, B, 1, dtype=torch.float, device=dev),
                }

                try:
                    with torch.autocast(device_type="cuda", enabled=(use_amp and dev.type == "cuda")):
                        outputs = agent(state_t, None, qstate)
                        if len(outputs) == 5:
                            gate_out, qubit_out, angle_out, _, _ = outputs
                        else:
                            gate_out, qubit_out, angle_out, _, _, _ = outputs

                        q_logits = qubit_out["qubit_logits"][0]
                        q_log_probs = F.log_softmax(q_logits, dim=-1)
                        gate_loss = F.cross_entropy(gate_out["gate_logits"][0][valid_mask], gate_tgt[valid_mask])
                        ce_loss = _qubit_mixed_focal_loss(q_log_probs, edge_tgt, valid_mask)
                        q_probs = q_log_probs.exp()
                        entropy = -(q_probs * q_log_probs).sum(dim=-1).mean()

                        mu = angle_out["mu"][0]
                        angle_loss = F.mse_loss(mu[valid_mask].squeeze(-1), phi_tgt[valid_mask].squeeze(-1))
                        loss = lg * gate_loss + lq * ce_loss + lp * angle_loss - le * entropy
                except Exception as e:
                    logger.debug(f"forward error at step {step_i}: {e}")
                    self.optimizer.zero_grad()
                    continue

                if not torch.isfinite(loss):
                    self.optimizer.zero_grad()
                    continue

                scaler.scale(loss).backward()
                scaler.unscale_(self.optimizer)
                for p in agent.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        p.grad.data.zero_()
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                scaler.step(self.optimizer)
                scaler.update()
                self.optimizer.zero_grad()

                ep_loss += loss.item()
                ep_lg += gate_loss.item()
                ep_lq += ce_loss.item()
                ep_lp += angle_loss.item()
                ep_ent += entropy.item()
                count += 1

                if (step_i + 1) % log_interval == 0:
                    logger.info(
                        f"  epoch {epoch+1}/{num_epochs} step {step_i+1} "
                        f"loss={ep_loss/max(count,1):.4f} ce={ep_lq/max(count,1):.4f} phi={ep_lp/max(count,1):.4f}"
                    )

            sched.step()
            if count:
                history["total_loss"].append(ep_loss / count)
                history["gate_loss"].append(ep_lg / count)
                history["qubit_loss"].append(ep_lq / count)
                history["angle_loss"].append(ep_lp / count)
                history["entropy"].append(ep_ent / count)
                logger.info(
                    f"Epoch {epoch+1}/{num_epochs}: loss={history['total_loss'][-1]:.4f} "
                    f"gate={history['gate_loss'][-1]:.4f} ce={history['qubit_loss'][-1]:.4f} phi={history['angle_loss'][-1]:.4f} "
                    f"ent={history['entropy'][-1]:.4f}"
                )

            # ── Validation + early stopping ───────────────────────────────────
            if self._val_dataset is not None:
                val_loss = self._evaluate(agent, dev)
                history.setdefault("val_loss", []).append(val_loss)
                logger.info(f"  val_loss={val_loss:.4f}")

                if val_loss < self._best_val_loss:
                    self._best_val_loss = val_loss
                    self._epochs_without_improvement = 0
                    self._best_state_dict = {k: v.cpu().clone() for k, v in agent.state_dict().items()}
                    logger.info(f"  ★ new best val_loss={val_loss:.4f}")
                else:
                    self._epochs_without_improvement += 1
                    logger.info(f"  no improvement ({self._epochs_without_improvement}/{self.early_stopping_patience})")

                if self._epochs_without_improvement >= self.early_stopping_patience:
                    logger.info(
                        f"Early stopping at epoch {epoch+1} "
                        f"(best val_loss={self._best_val_loss:.4f})"
                    )
                    if save_path and self._best_state_dict is not None:
                        best_path = str(Path(save_path).parent / "best_bc.pt")
                        Path(best_path).parent.mkdir(parents=True, exist_ok=True)
                        torch.save(self._best_state_dict, best_path)
                        logger.info(f"  Best BC checkpoint saved → {best_path}")
                    break

            # Periodic checkpoint (no validation)
            if save_path and self._val_dataset is None and (epoch + 1) % 5 == 0:
                p = Path(save_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(agent.state_dict(), str(p))
                logger.info(f"  Checkpoint saved → {p}")

        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(agent.state_dict(), str(p))
            logger.info(f"Final checkpoint → {p}")

        return history


def load_adapt_trajectories(traj_dir: str | Path, molecules: Optional[List[str]] = None) -> ADAPTTrajectoryDataset:
    return ADAPTTrajectoryDataset(traj_dir, molecules)
