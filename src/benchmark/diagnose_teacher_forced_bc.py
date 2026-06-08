#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for p in (SRC, SRC / "model", SRC / "benchmark"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmark.run_bc_ppo_benchmark import load_agent
from training.bc_trainer import ADAPTTrajectoryDataset, _bc_collate, precompute_mol_graph


def eval_checkpoint(checkpoint: str, hetero: bool, traj_dir: str, mol: str, device: str, max_steps: int):
    dev = torch.device(device)
    agent = load_agent(checkpoint, hetero, device)
    agent.eval()
    mol_graphs = {mol: precompute_mol_graph(mol)}
    ds = ADAPTTrajectoryDataset(
        traj_dir=traj_dir,
        molecules=[mol],
        max_samples_per_mol=10000,
        max_steps=max_steps,
        mol_graphs=mol_graphs,
    )
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=_bc_collate, num_workers=0)
    n = 0
    gate_ok = 0
    edge_ok1 = 0
    edge_ok3 = 0
    edge_ok5 = 0
    phi_abs = 0.0
    ce_sum = 0.0
    examples = []
    with torch.no_grad():
        for batch in loader:
            B = batch["state_arr"].shape[0]
            graph = batch["graph"].to(dev)
            gate_tgt = batch["gate_idx_tgt"].to(dev)
            edge_tgt = batch["edge_idx_tgt"].to(dev)
            phi_tgt = batch["phi_tgt"].to(dev)
            valid = edge_tgt >= 0
            if not valid.any():
                continue
            state_t = batch["state_arr"].to(dev).unsqueeze(0)
            qstate = {
                "graph": graph,
                "gate_idx": torch.zeros(1, B, dtype=torch.long, device=dev),
                "qubit_idx": torch.zeros(1, B, 1, dtype=torch.float, device=dev),
                "phi": torch.zeros(1, B, 1, dtype=torch.float, device=dev),
            }
            out = agent(state_t, None, qstate)
            if len(out) == 5:
                gate_out, qubit_out, angle_out, _, _ = out
            else:
                gate_out, qubit_out, angle_out, _, _, _ = out
            gate_logits = gate_out["gate_logits"][0]
            q_logits = qubit_out["qubit_logits"][0]
            mu = angle_out["mu"][0]
            gate_pred = gate_logits.argmax(dim=-1)
            k = min(5, q_logits.shape[-1])
            topk = q_logits.topk(k=k, dim=-1).indices
            valid_idx = valid.nonzero(as_tuple=False).view(-1)
            n_b = int(valid.sum().item())
            n += n_b
            gate_ok += int((gate_pred[valid] == gate_tgt[valid]).sum().item())
            edge_ok1 += int((q_logits.argmax(dim=-1)[valid] == edge_tgt[valid]).sum().item())
            edge_ok3 += int((topk[:, :min(3,k)][valid] == edge_tgt[valid].unsqueeze(-1)).any(dim=-1).sum().item())
            edge_ok5 += int((topk[valid] == edge_tgt[valid].unsqueeze(-1)).any(dim=-1).sum().item())
            phi_abs += float((mu[valid] - phi_tgt[valid]).abs().sum().item())
            ce_sum += float(F.cross_entropy(q_logits[valid], edge_tgt[valid], reduction="sum").item())
            if len(examples) < 12:
                for ii in valid_idx[: 12 - len(examples)]:
                    ii = int(ii.item())
                    examples.append({
                        "target_edge": int(edge_tgt[ii].item()),
                        "pred_edge": int(q_logits[ii].argmax().item()),
                        "top5": [int(x) for x in topk[ii].detach().cpu().tolist()],
                        "target_gate": int(gate_tgt[ii].item()),
                        "pred_gate": int(gate_pred[ii].item()),
                        "target_phi": float(phi_tgt[ii].item()),
                        "pred_phi": float(mu[ii].item()),
                    })
    return {
        "checkpoint": checkpoint,
        "hetero": hetero,
        "mol": mol,
        "n": n,
        "gate_acc": gate_ok / n if n else None,
        "edge_top1_acc": edge_ok1 / n if n else None,
        "edge_top3_acc": edge_ok3 / n if n else None,
        "edge_top5_acc": edge_ok5 / n if n else None,
        "phi_mae": phi_abs / n if n else None,
        "edge_ce": ce_sum / n if n else None,
        "examples": examples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--hetero", action="store_true")
    ap.add_argument("--traj_dir", default="src/data/trajectories_strong/round4b_c2h2_oversample5")
    ap.add_argument("--mol", default="C2H2")
    ap.add_argument("--max_steps", type=int, default=24)
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    print(json.dumps(eval_checkpoint(args.checkpoint, args.hetero, args.traj_dir, args.mol, args.device, args.max_steps), indent=2))


if __name__ == "__main__":
    main()
