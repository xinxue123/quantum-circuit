#!/usr/bin/env python3
"""
ADAPT-VQE Trajectory Generator for BC Training

Generates high-quality ADAPT-VQE trajectories for all molecules in MOLECULE_DB.
Each trajectory is a sequence of gate-selection steps where at each step the
ADAPT-VQE algorithm selects the excitation operator that maximally reduces energy.

Output: src/data/trajectories_adapt/<MOL>_adapt.json

Usage:
  # Generate for all molecules (slow, ~hours on CPU)
  python scripts/generate_trajectories.py

  # Quick test on small molecules
  python scripts/generate_trajectories.py --molecules H2,LiH,H2O --n-trajs 5

  # Use existing generator in src/model/
  python scripts/generate_trajectories.py --use-existing

Requires: pennylane, pennylane-lightning
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC  = ROOT / "src"
sys.path.insert(0, str(SRC / "model"))

DEFAULT_OUT = SRC / "data" / "trajectories_adapt"


def main():
    parser = argparse.ArgumentParser(description="ADAPT-VQE Trajectory Generator")
    parser.add_argument("--molecules",  default=None,
                        help="Comma-separated names, or 'all'")
    parser.add_argument("--n-trajs",    type=int, default=30,
                        help="Trajectories per molecule")
    parser.add_argument("--max-steps",  type=int, default=15,
                        help="Max ADAPT iterations per trajectory")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--out-dir",    default=str(DEFAULT_OUT))
    parser.add_argument("--screening-steps", type=int, default=30)
    parser.add_argument("--vqe-steps",  type=int, default=50)
    parser.add_argument("--use-existing", action="store_true",
                        help="Delegate to src/model/generate_adapt_trajectories.py")
    args = parser.parse_args()

    if args.use_existing:
        # Delegate to existing implementation
        from generate_adapt_trajectories import main as _main
        sys.argv = [
            "generate_adapt_trajectories.py",
            f"--output-dir={args.out_dir}",
            f"--n-trajs={args.n_trajs}",
            f"--max-steps={args.max_steps}",
            f"--seed={args.seed}",
            f"--pool-screening-steps={args.screening_steps}",
            f"--vqe-optimize-steps={args.vqe_steps}",
        ]
        if args.molecules:
            sys.argv.append(f"--molecules={args.molecules}")
        _main()
        return

    # Inline implementation using the same ADAPT-VQE logic
    import warnings
    warnings.filterwarnings("ignore")

    import json
    import numpy as np
    import pennylane as qml
    from pennylane import numpy as plnp
    from pennylane import qchem

    plnp.random.seed(args.seed)
    np.random.seed(args.seed)

    # Extended molecule database (30+ molecules)
    MOLECULE_DB = {
        # 2-electron
        "H2":       {"symbols":["H","H"],            "geom":[[0,0,-0.371],[0,0,0.371]],       "active_e":2,"n_orbs":2},
        # 4-electron
        "LiH":      {"symbols":["Li","H"],           "geom":[[0,0,-0.80],[0,0,0.80]],          "active_e":2,"n_orbs":4},
        "H2O":      {"symbols":["O","H","H"],        "geom":[[0,0,0.117],[0.757,0,-0.469],[-0.757,0,-0.469]], "active_e":4,"n_orbs":4},
        "CH4":      {"symbols":["C","H","H","H","H"],"geom":[[0,0,0],[0.629,0.629,0.629],[0.629,-0.629,-0.629],[-0.629,0.629,-0.629],[-0.629,-0.629,0.629]], "active_e":4,"n_orbs":4},
        "NH3":      {"symbols":["N","H","H","H"],    "geom":[[0,0,0.117],[0,0.939,-0.281],[0.814,-0.470,-0.281],[-0.814,-0.470,-0.281]], "active_e":4,"n_orbs":4},
        "HF":       {"symbols":["H","F"],            "geom":[[0,0,-0.45],[0,0,0.45]],           "active_e":4,"n_orbs":4},
        "BeH2":     {"symbols":["Be","H","H"],       "geom":[[0,0,0],[-1.33,0,0],[1.33,0,0]],  "active_e":2,"n_orbs":2},
        # 6-electron
        "C2H2":     {"symbols":["C","C","H","H"],    "geom":[[0,0,0.60],[0,0,-0.60],[0,0,1.24],[0,0,-1.24]], "active_e":6,"n_orbs":6},
        "C2H4":     {"symbols":["C","C","H","H","H","H"], "geom":[[0,0,0.67],[0,0,-0.67],[0.92,0,1.23],[-0.92,0,1.23],[0.92,0,-1.23],[-0.92,0,-1.23]], "active_e":6,"n_orbs":7},
        "CH2O":     {"symbols":["C","O","H","H"],    "geom":[[0,0,0],[0,0,1.20],[0.94,0,-0.49],[-0.94,0,-0.49]], "active_e":6,"n_orbs":6},
        "CO":       {"symbols":["C","O"],            "geom":[[0,0,-0.65],[0,0,0.65]],           "active_e":6,"n_orbs":6},
        "N2":       {"symbols":["N","N"],            "geom":[[0,0,-0.55],[0,0,0.55]],           "active_e":6,"n_orbs":6},
        "NO":       {"symbols":["N","O"],            "geom":[[0,0,-0.50],[0,0,0.50]],           "active_e":6,"n_orbs":6},
        "O2":       {"symbols":["O","O"],            "geom":[[0,0,-0.60],[0,0,0.60]],           "active_e":6,"n_orbs":6},
        "CO2":      {"symbols":["C","O","O"],        "geom":[[0,0,0],[0,0,1.16],[0,0,-1.16]],   "active_e":6,"n_orbs":7},
        "O3":       {"symbols":["O","O","O"],        "geom":[[0,0,0],[0,1.16,-0.39],[0,-1.16,-0.39]], "active_e":6,"n_orbs":7},
        "CH3F":     {"symbols":["C","F","H","H","H"],"geom":[[0,0,0],[0,0,1.36],[1.03,0,-0.53],[-0.51,0.89,-0.53],[-0.51,-0.89,-0.53]], "active_e":6,"n_orbs":7},
        "OH":       {"symbols":["O","H"],            "geom":[[0,0,-0.40],[0,0,0.40]],           "active_e":4,"n_orbs":5},
        "HCl":      {"symbols":["H","Cl"],           "geom":[[0,0,-0.70],[0,0,0.70]],           "active_e":4,"n_orbs":5},
        # OOD (larger)
        "CH4O":     {"symbols":["C","O","H","H","H","H"], "geom":[[0,0,0],[0,0,1.43],[1.03,0,-0.42],[-0.51,0.89,-0.42],[-0.51,-0.89,-0.42],[0,0,-0.75]], "active_e":6,"n_orbs":7},
        "C2H6":     {"symbols":["C","C","H","H","H","H","H","H"], "geom":[[0,0,0.76],[0,0,-0.76],[0.89,0,1.19],[-0.89,0,1.19],[0,1.02,0.76],[-0.89,0,-1.19],[0.89,0,-1.19],[0,-1.02,-0.76]], "active_e":6,"n_orbs":7},
        "CH3OH":    {"symbols":["C","O","H","H","H","H"], "geom":[[0,0,0],[0,0,1.43],[1.03,0,-0.42],[-0.51,0.89,-0.42],[-0.51,-0.89,-0.42],[0,0,-0.75]], "active_e":6,"n_orbs":7},
    }

    # select molecules
    if args.molecules is None or args.molecules == "all":
        mols = list(MOLECULE_DB.keys())
    else:
        mols = [m.strip() for m in args.molecules.split(",")]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"ADAPT-VQE Trajectory Generator")
    print(f"  Molecules:      {len(mols)}")
    print(f"  Trajs/molecule: {args.n_trajs}")
    print(f"  Max ADAPT steps:{args.max_steps}")
    print(f"  Output:         {out_dir}")
    print("=" * 60)

    total_gates = 0
    total_trajs = 0

    for mol_key in mols:
        mol_info = MOLECULE_DB.get(mol_key)
        if mol_info is None:
            print(f"[SKIP] {mol_key}: not in MOLECULE_DB")
            continue

        n_orbs   = mol_info["n_orbs"]
        n_qubits = 2 * n_orbs
        active_e = mol_info["active_e"]
        symbols  = mol_info["symbols"]
        geom_arr = np.array(mol_info["geom"], dtype=float)

        print(f"\n--- {mol_key} (active_e={active_e}, n_qubits={n_qubits}) ---")
        sys.stdout.flush()

        try:
            H, nq = qchem.molecular_hamiltonian(
                symbols, geom_arr,
                active_electrons=active_e,
                active_orbitals=n_orbs,
                basis="sto-3g",
            )

            # pool
            n_e_spatial = active_e // 2
            singles, doubles = qchem.excitations(n_e_spatial, nq)
            pool = [{"type": "SingleExcitation", "wires": list(w)} for w in singles]
            pool += [{"type": "DoubleExcitation",  "wires": list(w)} for w in doubles]

            if not pool:
                print(f"  [SKIP] empty pool")
                continue

            # HF state
            hf_sp = qchem.hf_state(n_e_spatial, n_orbs)
            hf_spin = np.zeros(nq, dtype=np.float64)
            for i in range(n_orbs):
                if hf_sp[i] == 1:
                    hf_spin[2*i]   = 1.0
                    hf_spin[2*i+1] = 1.0

            all_samples = []
            n_done      = 0

            for traj_i in range(args.n_trajs):
                rng_t = np.random.RandomState(args.seed + traj_i * 1000 + 17)
                current_gates = []
                current_pool  = pool.copy()
                traj_samples  = []
                E_prev        = None

                for step in range(args.max_steps):
                    if not current_pool:
                        break

                    dev_qml = qml.device("lightning.qubit", wires=nq)
                    frozen  = plnp.array([g["phi"] for g in current_gates],
                                         requires_grad=False)

                    @qml.qnode(dev_qml, interface="autograd")
                    def circuit_current(params):
                        qml.BasisState(hf_spin, wires=range(nq))
                        for i, g in enumerate(current_gates):
                            if g["type"] == "SingleExcitation":
                                qml.SingleExcitation(params[i], wires=g["wires"])
                            else:
                                qml.DoubleExcitation(params[i], wires=g["wires"])
                        return qml.expval(H)

                    E_before = float(circuit_current(frozen))

                    best_gate   = None
                    best_delta  = -np.inf
                    best_phi    = 0.0

                    for cand in current_pool:
                        @qml.qnode(dev_qml, interface="autograd")
                        def sc(param):
                            qml.BasisState(hf_spin, wires=range(nq))
                            for i, g in enumerate(current_gates):
                                if g["type"] == "SingleExcitation":
                                    qml.SingleExcitation(frozen[i], wires=g["wires"])
                                else:
                                    qml.DoubleExcitation(frozen[i], wires=g["wires"])
                            if cand["type"] == "SingleExcitation":
                                qml.SingleExcitation(param[0], wires=cand["wires"])
                            else:
                                qml.DoubleExcitation(param[0], wires=cand["wires"])
                            return qml.expval(H)

                        opt   = qml.GradientDescentOptimizer(stepsize=0.05)
                        p0    = plnp.array([rng_t.uniform(-0.2, 0.2)],
                                           requires_grad=True)
                        E_sc  = float(sc(p0))
                        for ss in range(args.screening_steps):
                            p0, E_new = opt.step_and_cost(sc, p0)
                            if abs(E_sc - E_new) < 1e-8 and ss > 5:
                                break
                            E_sc = E_new
                        delta = E_before - float(E_sc)
                        if delta > best_delta:
                            best_delta = delta
                            best_gate  = {**cand, "phi": float(p0[0])}
                            best_phi   = float(p0[0])

                    if best_gate is None or best_delta < 1e-8:
                        break

                    # full re-optimise with new gate
                    new_gates = current_gates + [best_gate]

                    @qml.qnode(dev_qml, interface="autograd")
                    def circuit_full(params):
                        qml.BasisState(hf_spin, wires=range(nq))
                        for i, g in enumerate(new_gates):
                            if g["type"] == "SingleExcitation":
                                qml.SingleExcitation(params[i], wires=g["wires"])
                            else:
                                qml.DoubleExcitation(params[i], wires=g["wires"])
                        return qml.expval(H)

                    all_p = plnp.array([g["phi"] for g in new_gates], requires_grad=True)
                    opt_v = qml.GradientDescentOptimizer(stepsize=0.05)
                    for _ in range(args.vqe_steps):
                        all_p, E_after = opt_v.step_and_cost(circuit_full, all_p)

                    E_after   = float(E_after)
                    delta_E   = E_before - E_after
                    best_gate["phi"] = float(all_p[-1])

                    traj_samples.append({
                        "type":    best_gate["type"],
                        "wires":   best_gate["wires"],
                        "phi":     best_gate["phi"],
                        "mol":     mol_key,
                        "step":    step,
                        "energy":  E_after,
                        "delta_E": delta_E,
                    })

                    current_gates.append(best_gate)
                    current_pool = [
                        p for p in current_pool
                        if not (p["type"] == best_gate["type"] and
                                p["wires"] == best_gate["wires"])
                    ]
                    E_prev = E_after

                    if delta_E < 1e-4:
                        break

                all_samples.extend(traj_samples)
                n_done += 1
                if traj_i % max(1, args.n_trajs//5) == 0:
                    print(f"  traj {traj_i+1}/{args.n_trajs}  gates={len(traj_samples)}")
                    sys.stdout.flush()

            out_path = out_dir / f"{mol_key}_adapt.json"
            with open(out_path, "w") as f:
                json.dump(all_samples, f, indent=2)

            total_gates += len(all_samples)
            total_trajs += n_done
            print(f"  → {len(all_samples)} samples in {out_path.name}")

        except Exception as exc:
            import traceback
            print(f"  ERROR: {exc}")
            traceback.print_exc()

    print(f"\nDone. Total {total_trajs} trajectories, {total_gates} gate samples.")


if __name__ == "__main__":
    main()
