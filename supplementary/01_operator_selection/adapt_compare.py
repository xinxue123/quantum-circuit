#!/usr/bin/env python3
"""Incremental ADAPT-style construction in an active space, with three operator-
selection strategies, to (a) reach chemical accuracy at larger active spaces by
warm-started incremental optimization, and (b) quantify amortization vs ADAPT-VQE.

  gradient : standard ADAPT-VQE (pick max-|gradient| pool operator each iteration)
  policy   : our learned policy's operator ordering (from an env rollout)
  random   : random ordering (control)

Reports, per molecule: #operators and #optimization function-evals to reach
chemical accuracy, and the SELECTION cost (energy/gradient evaluations spent
choosing operators) -- the quantity the learned policy amortizes.
"""
from __future__ import annotations
import sys, time, json, argparse
from pathlib import Path
import numpy as np
ROOT = Path("/home/ucas/workspace/QC_base_graph")
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"src/model")); sys.path.insert(0, str(ROOT/"scripts"))
import pennylane as qml
from pennylane import numpy as pnp
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
import mol_db
CHEM = 1.6  # mHa

def setup(mol):
    H, nq = mol_db.build_hamiltonian(mol)
    fci = float(np.real(eigsh(H.sparse_matrix(wire_order=range(nq)).tocsr(), k=1, which="SA",
                              return_eigenvectors=False, tol=1e-9, maxiter=20000)[0]))
    ae = mol_db.MOL_DB[mol]["ae"]
    hf = qml.qchem.hf_state(ae, nq)
    s, d = qml.qchem.excitations(ae, nq)
    pool = [("S", tuple(w)) for w in s] + [("D", tuple(w)) for w in d]
    dev = qml.device("lightning.qubit", wires=nq)
    @qml.qnode(dev, diff_method="adjoint")
    def energy(params, ops):
        qml.BasisState(np.array(hf), wires=range(nq))
        for p, (t, w) in zip(params, ops):
            (qml.SingleExcitation if t == "S" else qml.DoubleExcitation)(p, wires=list(w))
        return qml.expval(H)
    return H, nq, fci, hf, pool, energy

def opt(energy, ops, theta0):
    if len(ops) == 0:
        return np.array([]), float(energy(pnp.array([]), ops)), 0
    cnt = {"n": 0}
    def cost(x):
        cnt["n"] += 1; return float(energy(pnp.array(x, requires_grad=True), ops))
    def jac(x):
        g = qml.grad(energy)(pnp.array(x, requires_grad=True), ops); return np.array(g, dtype=float)
    r = minimize(cost, np.asarray(theta0, float), jac=jac, method="BFGS", options={"maxiter": 200, "gtol": 1e-6})
    return r.x, float(r.fun), cnt["n"]

_LEARNED = {"model": None, "mu": None, "sd": None}

def _load_learned(model_path):
    import torch
    from train_readout import Readout
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    m = Readout(d=ck["d"]); m.load_state_dict(ck["state_dict"]); m.eval()
    _LEARNED.update(model=m, mu=ck["mu"], sd=ck["sd"])

def run(mol, mode, policy_order=None, max_ops=80, seed=0, pool=None, model_path=None, allow_repeat=False):
    H, nq, fci, hf, full_pool, energy = setup(mol)
    if pool is None:
        pool = full_pool
    rng = np.random.default_rng(seed)
    sel_idx = []            # indices into pool, in chosen order
    theta = np.array([])
    nfev = 0; sel_cost = 0  # sel_cost = selection energy/grad evaluations
    order = None
    if mode == "policy": order = list(policy_order)
    elif mode == "random": order = list(rng.permutation(len(pool)))
    elif mode == "static":
        # ONE-SHOT screening: |dE/dθ_i| of each operator at the HF reference,
        # computed once (single pass). This is the physical quantity the
        # heterogeneous graph encodes on its excitation edges (coupling magnitude),
        # so a graph readout can reproduce it; cost is O(pool) once, not per step.
        sc = []
        for op in pool:
            x = pnp.array([0.0], requires_grad=True)
            gg = float(np.array(qml.grad(energy)(x, [op]), dtype=float)[0]); sel_cost += 1
            sc.append(abs(gg))
        order = list(np.argsort(sc)[::-1])
    elif mode == "graph":
        # Rank operators DIRECTLY by the heterogeneous graph's encoded edge feature
        # (coeff_sum = Hamiltonian coupling magnitude per excitation). ZERO quantum
        # evaluations for selection -- a pure classical readout of the graph.
        import gym_env_adapt as _ge
        occ, vir = _ge.hf_occ_virt_sets(mol_db.MOL_DB[mol]["ae"], nq)
        buckets = _ge.collect_double_candidates_with_coeff(H, occ, vir)
        coup = {}
        for info in buckets.values():
            coup[tuple(info["wires"])] = info.get("coeff_sum", 0.0)
        def score(op):
            t, w = op
            return coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
        sc = [score(op) for op in pool]
        order = list(np.argsort(sc)[::-1])
        sel_cost = 0  # pure classical graph readout
    elif mode == "learned":
        # SUPERVISED GNN-style readout (replaces PPO): score each operator from the
        # heterogeneous graph's encoded features (coupling + orbital z/corr weights),
        # using the trained model. Zero quantum evaluations for selection.
        import torch, gym_env_adapt as _ge
        if _LEARNED["model"] is None:
            _load_learned(model_path or str(ROOT/"outputs/phase1_20260531_085133/readout_model.pt"))
        occ, vir = _ge.hf_occ_virt_sets(mol_db.MOL_DB[mol]["ae"], nq)
        bk = _ge.collect_double_candidates_with_coeff(H, occ, vir)
        coup = {tuple(i["wires"]): float(i.get("coeff_sum", 0.0)) for i in bk.values()}
        zc = _ge.h_stats_and_adjacency_from_H(H, nq)
        z_w = np.asarray(zc[0], dtype=float); cw = np.asarray(zc[1], dtype=float)
        mu, sd = _LEARNED["mu"], _LEARNED["sd"]; m = _LEARNED["model"]
        sc = []
        for (t, w) in pool:
            if t != "D":
                sc.append(-1e9); continue
            cs = coup.get(tuple(w), coup.get(tuple(sorted(w)), 0.0))
            f = np.array([cs] + [z_w[k] for k in w] + [cw[k] for k in w], dtype=float)
            with torch.no_grad():
                sc.append(float(m(torch.tensor((f - mu) / sd, dtype=torch.float32).unsqueeze(0))))
        order = list(np.argsort(sc)[::-1])
        sel_cost = 0  # classical learned readout, no quantum evals
    t0 = time.time()
    for it in range(max_ops):
        remaining = list(range(len(pool))) if allow_repeat else [i for i in range(len(pool)) if i not in sel_idx]
        if not remaining: break
        if mode == "gradient":
            # ADAPT criterion: |dE/dθ| of adding each remaining operator at θ=0
            best, bg = remaining[0], -1.0
            base_ops = [pool[i] for i in sel_idx]
            for i in remaining:
                ops = base_ops + [pool[i]]
                x = pnp.array(list(theta) + [0.0], requires_grad=True)
                g = float(np.array(qml.grad(energy)(x, ops), dtype=float)[-1])
                sel_cost += 1
                if abs(g) > bg: bg, best = abs(g), i
            nxt = best
        else:
            nxt = next((i for i in order if i not in sel_idx), None)
            sel_cost += 1
            if nxt is None: break
        sel_idx.append(nxt)
        ops = [pool[i] for i in sel_idx]
        theta, E, fc = opt(energy, ops, list(theta) + [0.0]); nfev += fc
        err = abs(E - fci) * 1000
        if err <= CHEM:
            return dict(mol=mol, mode=mode, n_ops=len(sel_idx), err_mHa=err, chem=True,
                        nfev=nfev, sel_cost=sel_cost, pool=len(pool), t=time.time()-t0)
    return dict(mol=mol, mode=mode, n_ops=len(sel_idx), err_mHa=err, chem=False,
                nfev=nfev, sel_cost=sel_cost, pool=len(pool), t=time.time()-t0)

def get_policy_pool(mol, ckpt, K):
    """The learned policy's top-K proposed operators (one rollout / inference)."""
    import torch, run_ablation as ra, eval_fci
    from training.bc_trainer import precompute_mol_graph
    ra._BUILD_ENV_MAX_STEPS = K
    env = ra.build_env(mol); env.is_eval = True; env.final_opt_steps_eval = 0
    agent = ra.load_agent(ckpt, True, "cpu")
    g = precompute_mol_graph(mol); g = g.to(torch.device("cpu")) if g is not None else g
    eval_fci.rollout_once(agent, env, g, torch.device("cpu"), K)
    seen, out = set(), []
    for gate in env.ansatz_gates:
        t = "S" if gate["type"] == "SingleExcitation" else "D"
        key = (t, tuple(gate["wires"]))
        if key not in seen:
            seen.add(key); out.append(key)
    return out


def run_hybrid(mol, ckpt, K=40, max_ops=60, seed=0):
    """Policy-shortlist hybrid: policy proposes top-K operators (one inference),
    gradient screening runs ONLY within that shortlist + incremental optimization."""
    pool = get_policy_pool(mol, ckpt, K)
    r = run(mol, "gradient", max_ops=max_ops, pool=pool, seed=seed)
    r["mode"] = "hybrid"; r["pool"] = len(pool)
    return r


def run_policy(mol, ckpt, max_ops=40, seed=0):
    """Our method: policy proposes the operator ORDER (one inference), then
    incremental warm-started optimization grows the ansatz to chemical accuracy."""
    import torch, run_ablation as ra, eval_fci
    from training.bc_trainer import precompute_mol_graph
    from benchmark.reference_energies import get_reference_energy
    ra._BUILD_ENV_MAX_STEPS = max_ops
    env = ra.build_env(mol); env.is_eval = True; env.final_opt_steps_eval = 0
    agent = ra.load_agent(ckpt, True, "cpu")
    g = precompute_mol_graph(mol)
    g = g.to(torch.device("cpu")) if g is not None else g
    eval_fci.rollout_once(agent, env, g, torch.device("cpu"), max_ops)
    fci = get_reference_energy(mol)
    efn = env._qnode_final_circuit
    N = len(env.ansatz_gates)
    if N == 0 or efn is None:
        return dict(mol=mol, mode="policy", n_ops=0, chem=False, nfev=0, sel_cost=0, t=0.0)
    t0 = time.time(); theta = np.zeros(N); nfev = 0
    for k in range(1, N + 1):
        def cost(xk):
            t = pnp.array(np.concatenate([xk, np.zeros(N - k)]), requires_grad=True)
            return float(efn(t))
        def jac(xk):
            t = pnp.array(np.concatenate([xk, np.zeros(N - k)]), requires_grad=True)
            return np.array(qml.grad(efn)(t), dtype=float)[:k]
        r = minimize(cost, list(theta[:k - 1]) + [0.0], jac=jac, method="BFGS",
                     options={"maxiter": 200, "gtol": 1e-6})
        theta[:k] = r.x; nfev += int(r.nfev)
        err = abs(float(r.fun) - fci) * 1000
        if err <= CHEM:
            return dict(mol=mol, mode="policy", n_ops=k, err_mHa=err, chem=True,
                        nfev=nfev, sel_cost=k, pool=N, t=time.time() - t0)
    return dict(mol=mol, mode="policy", n_ops=N, err_mHa=err, chem=False,
                nfev=nfev, sel_cost=N, pool=N, t=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT/"outputs/phase1_20260531_085133/seed0/hetero_ppo.pt"))
    ap.add_argument("--mol", required=True)
    ap.add_argument("--mode", default="gradient", choices=["gradient", "random", "policy", "hybrid", "static", "graph", "learned"])
    ap.add_argument("--K", type=int, default=40)
    ap.add_argument("--model", default=str(ROOT/"outputs/phase1_20260531_085133/readout_model.pt"))
    ap.add_argument("--repeat", action="store_true", help="allow operator repetition (true ADAPT-VQE)")
    ap.add_argument("--max_ops", type=int, default=80)
    a = ap.parse_args()
    if a.mode == "policy":
        r = run_policy(a.mol, a.ckpt, max_ops=a.max_ops)
    elif a.mode == "hybrid":
        r = run_hybrid(a.mol, a.ckpt, K=a.K, max_ops=a.max_ops)
    elif a.mode == "learned":
        r = run(a.mol, "learned", max_ops=a.max_ops, model_path=a.model)
    else:
        r = run(a.mol, a.mode, max_ops=a.max_ops, allow_repeat=a.repeat)
    print(json.dumps(r))
