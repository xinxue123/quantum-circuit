#!/usr/bin/env python3
"""FCI-referenced evaluation for the hetero/homo ablation.

Additive to scripts/run_ablation.py: loads a trained checkpoint, rolls out a
greedy policy on each molecule, and reports the ABSOLUTE energy error vs the
exact ground-state reference (reference_energies.json) in milli-Hartree, plus
a chemical-accuracy (<= 1.6 mHa) success flag and correlation-energy recovery.

Usage:
  python scripts/eval_fci.py \
      --hetero_ckpt outputs/ablation_X/hetero_bc.pt \
      --homo_ckpt   outputs/ablation_X/homo_bc.pt \
      --molecules H2,LiH,HF,H2O,NH3,CH4 \
      --device cuda:0 --eval_eps 3 --max_steps 15 \
      --out outputs/ablation_X/fci_eval.json
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "model"))
sys.path.insert(0, str(ROOT / "scripts"))

# reuse the canonical env/agent factories from the ablation driver
import run_ablation as _ra  # noqa: E402
from run_ablation import build_env, load_agent  # noqa: E402
from training.bc_trainer import precompute_mol_graph  # noqa: E402
from benchmark.reference_energies import get_reference_energy  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("eval_fci")

CHEM_ACC_HA = 0.0016  # 1.6 mHa
RANDOM_SEL = False  # random operator-selection baseline
import random as _rnd


def rollout_once(agent, env, ham_graph, dev, max_steps):
    reset_out = env.reset()
    state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
    hidden = None
    done = False
    used_edges = set()
    for _ in range(max_steps):
        if done:
            break
        state_t = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(dev)
        qstate = {
            "graph": ham_graph,
            "gate_idx": torch.zeros(1, 1, dtype=torch.long, device=dev),
            "qubit_idx": torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
            "phi": torch.zeros(1, 1, 1, dtype=torch.float, device=dev),
        }
        with torch.no_grad():
            go, qo, ao, _, _, hidden = agent(state_t, hidden, qstate)
        if RANDOM_SEL:
            gate_a = _rnd.randint(0, go["gate_logits"].shape[-1] - 1)
            K = qo["qubit_logits"].shape[-1]
            choices = [i for i in range(K) if i not in used_edges]
            edge_a = _rnd.choice(choices) if choices else 0
        else:
            gate_a = go["gate_logits"][0, 0].argmax().item()
            _ql = qo["qubit_logits"][0, 0].clone()
            for _u in used_edges:
                _ql[_u] = -1e9
            edge_a = int(_ql.argmax())
        used_edges.add(edge_a)
        phi_a = ao["mu"][0, 0, 0].item()
        try:
            state, reward, done, obs = env.step((gate_a, edge_a, [phi_a]))
        except Exception as e:
            logger.debug(f"step error: {e}")
            done = True
    basic = float(getattr(env, "basic_energy", 0.0))
    pre = getattr(env, "pre_final_energy", None)
    post = getattr(env, "post_final_energy", None)
    cur = float(getattr(env, "energy", 0.0))
    if pre is None:
        pre = cur
    if post is None:
        post = cur
    return basic, float(pre), float(post)


def evaluate(agent, molecules, dev, n_eps, max_steps, opt_steps=None, opt_method=None):
    agent.eval()
    out = {}
    for mol in molecules:
        try:
            ref = get_reference_energy(mol)
        except Exception as e:
            logger.warning(f"  [skip] {mol}: no reference ({e})")
            continue
        try:
            env = build_env(mol)
            env.is_eval = True
            if opt_steps is not None:
                # controlled terminal-optimization budget (default 500 is slow)
                env.final_opt_steps_eval = int(opt_steps)
            if opt_method is not None:
                # default 'adam' is finite-difference; 'BFGS'/'L-BFGS-B' converge far better
                env.final_opt_method_eval = str(opt_method)
        except Exception as e:
            logger.warning(f"  [skip] {mol}: env build failed ({e})")
            continue
        ham_graph = precompute_mol_graph(mol)
        if ham_graph is not None:
            ham_graph = ham_graph.to(dev)
        pres, posts, basics = [], [], []
        for _ in range(n_eps):
            b, pre, post = rollout_once(agent, env, ham_graph, dev, max_steps)
            basics.append(b)
            pres.append(pre)
            posts.append(post)
        basic = float(np.mean(basics))
        # best (lowest) energy across episodes is the operative VQE result
        best_pre = float(np.min(pres))
        best_post = float(np.min(posts))
        err_pre = abs(best_pre - ref) * 1000.0   # mHa
        err_post = abs(best_post - ref) * 1000.0  # mHa
        corr_total = basic - ref
        rec_post = (basic - best_post) / corr_total if abs(corr_total) > 1e-9 else 0.0
        out[mol] = {
            "reference": ref,
            "hf_energy": basic,
            "best_pre_opt_energy": best_pre,
            "best_post_opt_energy": best_post,
            "err_pre_mHa": err_pre,
            "err_post_mHa": err_post,
            "chem_acc_pre": bool(err_pre <= CHEM_ACC_HA * 1000.0),
            "chem_acc_post": bool(err_post <= CHEM_ACC_HA * 1000.0),
            "corr_recovery_post": float(rec_post),
            "n_eps": n_eps,
        }
        r = out[mol]
        logger.info(
            f"  {mol:8s} ref={ref:+.5f} HF={basic:+.5f} "
            f"E_post={best_post:+.5f} err_post={err_post:7.2f} mHa "
            f"chem_acc={r['chem_acc_post']} rec={rec_post*100:5.1f}%"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hetero_ckpt", default="")
    ap.add_argument("--homo_ckpt", default="")
    ap.add_argument("--molecules", default="H2,LiH,HF,H2O,NH3,CH4")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval_eps", type=int, default=1)  # rollout is greedy/deterministic
    ap.add_argument("--max_steps", type=int, default=15)
    ap.add_argument("--opt_steps", type=int, default=None,
                    help="terminal-optimization budget for eval (env default 500)")
    ap.add_argument("--random", action="store_true", help="random operator-selection baseline")
    ap.add_argument("--opt_method", default=None,
                    help="terminal optimizer: adam (default, finite-diff) | BFGS | L-BFGS-B | Powell")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    mols = [m.strip() for m in args.molecules.split(",") if m.strip()]
    globals()['RANDOM_SEL'] = bool(args.random)
    dev = args.device
    # ensure the env terminal step (and its final optimization) actually fires:
    # build_env sizes env.max_steps from this module global.
    _ra._BUILD_ENV_MAX_STEPS = args.max_steps
    results = {}
    for name, ckpt, hetero in [("hetero", args.hetero_ckpt, True),
                               ("homo", args.homo_ckpt, False)]:
        if not ckpt:
            continue
        if not Path(ckpt).exists():
            logger.warning(f"checkpoint missing: {ckpt}")
            continue
        logger.info(f"=== Evaluating {name} ({ckpt}) ===")
        agent = load_agent(ckpt, hetero, dev)
        results[name] = evaluate(agent, mols, dev, args.eval_eps, args.max_steps,
                                 opt_steps=args.opt_steps, opt_method=args.opt_method)

    payload = {"results": results, "molecules": mols, "chem_acc_mHa": 1.6}
    out_path = Path(args.out) if args.out else None
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        # CSV alongside
        csv_path = out_path.with_suffix(".csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["variant", "molecule", "reference", "hf",
                        "E_post", "err_post_mHa", "chem_acc_post",
                        "corr_recovery_post"])
            for variant, md in results.items():
                for mol, r in md.items():
                    w.writerow([variant, mol, r["reference"], r["hf_energy"],
                                r["best_post_opt_energy"], r["err_post_mHa"],
                                r["chem_acc_post"], r["corr_recovery_post"]])
        logger.info(f"Wrote {out_path} and {csv_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
