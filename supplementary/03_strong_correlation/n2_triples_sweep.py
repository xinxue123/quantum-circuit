#!/usr/bin/env python3
"""
Code-aligned N2 triple-prefix sweep without modifying mol_db.py.

Default behaviour intentionally follows the released legacy coordinate contract:
the numerical separation is passed directly to mol_db.build_hamiltonian(), without
assigning an Angstrom label or performing a unit conversion.

Examples
--------
# Legacy/code-aligned numerical separation:
python n2_triples_sweep.py 2.50 12,40,80,200,400

# Optional spin-projection-preserving high-rank pool (164 triples):
python n2_triples_sweep.py 2.50 12,40,80,120,164 --preserve-sz

# Quick pipeline/gradient diagnostic:
python n2_triples_sweep.py 2.50 1 --smoke --check-gradient
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane.fermi import FermiA, FermiC, jordan_wigner
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh, expm_multiply, norm as sparse_norm

ROOT = Path("/work/home/lihao/workspace/quantum-circuit")
for rel in ("src", "src/model", "scripts"):
    sys.path.insert(0, str(ROOT / rel))

import mol_db  # noqa: E402


CHEM_MHA = 1.6


def parse_args():
    parser = argparse.ArgumentParser(
        description="N2 S+D+Top-K triples sweep on the legacy mol_db execution path."
    )
    parser.add_argument(
        "separation",
        nargs="?",
        type=float,
        default=2.50,
        help="Raw numerical N-N separation passed to the legacy Hamiltonian interface.",
    )
    parser.add_argument(
        "klist",
        nargs="?",
        default="12,40,80,200,400",
        help="Comma-separated triple-prefix sizes.",
    )
    parser.add_argument(
        "--preserve-sz",
        action="store_true",
        help="Filter high-rank excitations to preserve alpha/beta counts (164 triples).",
    )
    parser.add_argument(
        "--check-gradient",
        action="store_true",
        help="Compare the analytic adjoint gradient with finite differences.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use short optimizer limits for pipeline debugging, not publication results.",
    )
    parser.add_argument("--sd-maxiter", type=int, default=None)
    parser.add_argument("--sdt-maxiter", type=int, default=None)
    return parser.parse_args()


def parse_klist(text):
    values = sorted({int(x.strip()) for x in text.split(",") if x.strip()})
    if not values or values[0] < 0:
        raise ValueError("KLIST must contain non-negative integers.")
    return values


def build_n2_hamiltonian(raw_separation):
    """
    Construct N2 from the existing database metadata while preserving the old
    coordinate contract: raw numbers are passed directly to mol_db.
    """
    entry = mol_db.MOL_DB["N2"]
    coords = [
        [0.0, 0.0, -raw_separation / 2.0],
        [0.0, 0.0,  raw_separation / 2.0],
    ]
    return (
        mol_db.build_hamiltonian(
            symbols=entry["symbols"],
            coords=coords,
            ae=entry["ae"],
            ao=entry["ao"],
        ),
        int(entry["ae"]),
        int(entry["ao"]),
        coords,
    )


def basis_state_vector(bitstring):
    state = np.zeros(1 << len(bitstring), dtype=np.complex128)
    state[int("".join(str(int(x)) for x in bitstring), 2)] = 1.0
    return state


def fixed_particle_fci(Hs, nq, nelec):
    """Ground-state energy in the fixed-N electron sector."""
    basis = np.fromiter(
        (idx for idx in range(1 << nq) if idx.bit_count() == nelec),
        dtype=np.int64,
    )
    if basis.size == 0:
        raise RuntimeError("The requested fixed-particle sector is empty.")
    Hn = Hs[basis][:, basis]
    energy = eigsh(
        Hn,
        k=1,
        which="SA",
        return_eigenvectors=False,
        tol=1e-10,
        maxiter=20000,
    )[0]
    return float(np.real(energy)), int(basis.size)


def spin_signature(wires):
    n_even = sum(int(w) % 2 == 0 for w in wires)
    return n_even, len(wires) - n_even


def high_rank_allowed(occupied_wires, virtual_wires, preserve_sz):
    if not preserve_sz:
        return True
    return spin_signature(occupied_wires) == spin_signature(virtual_wires)


def sd_generator(kind, wires, nq):
    if kind == "S":
        gate = qml.SingleExcitation(0.1, wires=list(wires))
    elif kind == "D":
        gate = qml.DoubleExcitation(0.1, wires=list(wires))
    else:
        raise ValueError(f"Unknown excitation kind: {kind}")

    # Matches the released H6 scripts: anti-Hermitian A with U(theta)=exp(theta A).
    observable_generator = qml.generator(gate, format="observable")
    A = (
        1j
        * observable_generator.sparse_matrix(wire_order=range(nq)).tocsr()
    ).astype(np.complex128)
    return A


def triple_generator(occupied_wires, virtual_wires, nq):
    """
    Legacy high-rank convention used by the H6 scripts: A = T - T†.
    The missing 1/2 only rescales the variational parameter and all triple scores
    by the same common factor; it is retained here for code alignment.
    """
    i, j, k = map(int, occupied_wires)
    a, b, c = map(int, virtual_wires)

    T = (
        FermiC(a) * FermiC(b) * FermiC(c)
        * FermiA(k) * FermiA(j) * FermiA(i)
    )
    Td = (
        FermiC(i) * FermiC(j) * FermiC(k)
        * FermiA(c) * FermiA(b) * FermiA(a)
    )

    A = (
        jordan_wigner(T - Td)
        .sparse_matrix(wire_order=range(nq))
        .tocsr()
        .astype(np.complex128)
    )
    antihermitian_error = float(sparse_norm(A.getH() + A))
    if antihermitian_error > 1e-10:
        raise RuntimeError(
            f"Triple generator is not anti-Hermitian: {antihermitian_error:.3e}"
        )
    return A


def build_state(parameters, generators, psi_hf):
    state = psi_hf.copy()
    for theta, generator in zip(parameters, generators):
        state = expm_multiply(float(theta) * generator, state)
    return state


def make_energy_gradient(generators, Hs, psi_hf):
    def energy_gradient(parameters):
        state = build_state(parameters, generators, psi_hf)
        Hstate = Hs @ state
        energy = float(np.real(np.vdot(state, Hstate)))

        adjoint_state = Hstate
        backward_state = state
        gradient = np.zeros(len(parameters), dtype=float)

        for idx in range(len(parameters) - 1, -1, -1):
            generator = generators[idx]
            gradient[idx] = 2.0 * np.real(
                np.vdot(adjoint_state, generator @ backward_state)
            )
            inverse_theta = -float(parameters[idx])
            backward_state = expm_multiply(
                inverse_theta * generator, backward_state
            )
            adjoint_state = expm_multiply(
                inverse_theta * generator, adjoint_state
            )

        return energy, gradient

    return energy_gradient


def finite_difference_check(energy_gradient, parameters, ncheck=4, eps=1e-6):
    _, analytic = energy_gradient(parameters)
    indices = list(range(min(ncheck, len(parameters))))
    rows = []
    for idx in indices:
        xp = parameters.copy()
        xm = parameters.copy()
        xp[idx] += eps
        xm[idx] -= eps
        ep = energy_gradient(xp)[0]
        em = energy_gradient(xm)[0]
        numeric = (ep - em) / (2.0 * eps)
        rows.append(
            {
                "index": idx,
                "analytic": float(analytic[idx]),
                "finite_difference": float(numeric),
                "abs_error": float(abs(analytic[idx] - numeric)),
            }
        )
    return rows


def optimize(generators, x0, Hs, psi_hf, maxiter):
    energy_gradient = make_energy_gradient(generators, Hs, psi_hf)
    result = minimize(
        energy_gradient,
        np.asarray(x0, dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": maxiter,
            "ftol": 1e-12,
            "gtol": 1e-9,
            "maxls": 50,
        },
    )
    jac = np.asarray(result.jac, dtype=float)
    diagnostics = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "nit": int(result.nit),
        "nfev": int(result.nfev),
        "grad_inf": float(np.max(np.abs(jac))) if jac.size else 0.0,
    }
    return np.asarray(result.x), float(result.fun), diagnostics


def main():
    args = parse_args()
    klist = parse_klist(args.klist)

    (H, nq), ae, ao, coords = build_n2_hamiltonian(args.separation)
    if (ae, ao, nq) != (6, 6, 12):
        raise RuntimeError(
            f"Expected N2 CAS(6,6) and 12 qubits; got ae={ae}, ao={ao}, nq={nq}."
        )

    Hs = H.sparse_matrix(wire_order=range(nq)).tocsr().astype(np.complex128)
    fci, sector_dim = fixed_particle_fci(Hs, nq, ae)

    hf = np.asarray(qml.qchem.hf_state(ae, nq), dtype=np.int8)
    psi_hf = basis_state_vector(hf)
    occupied = [wire for wire in range(nq) if hf[wire] == 1]
    virtual = [wire for wire in range(nq) if hf[wire] == 0]

    # Keep the original S/D pool convention. qchem.excitations defaults to delta_sz=0.
    singles, doubles = qml.qchem.excitations(ae, nq)
    A_sd = [sd_generator("S", wires, nq) for wires in singles]
    A_sd += [sd_generator("D", wires, nq) for wires in doubles]

    sd_maxiter = args.sd_maxiter or (5 if args.smoke else 600)
    sdt_maxiter = args.sdt_maxiter or (5 if args.smoke else 1000)

    print(
        f"N2 legacy input separation={args.separation:.8f}; "
        f"coords={coords}; ae={ae}; ao={ao}; nq={nq}; "
        f"fixed-N sector_dim={sector_dim}; FCI={fci:.12f}; "
        f"#S={len(singles)}; #D={len(doubles)}; #S+D={len(A_sd)}; "
        f"preserve_sz_high_rank={args.preserve_sz}",
        flush=True,
    )

    if args.check_gradient:
        checker = make_energy_gradient(A_sd, Hs, psi_hf)
        probe = np.zeros(len(A_sd), dtype=float)
        # A small nonzero probe tests propagation through more than one gate.
        probe[: min(4, len(probe))] = np.array([0.013, -0.009, 0.006, -0.004])[
            : min(4, len(probe))
        ]
        print(
            "gradient_check="
            + json.dumps(finite_difference_check(checker, probe), indent=2),
            flush=True,
        )

    theta_sd, E_sd, diag_sd = optimize(
        A_sd, np.zeros(len(A_sd)), Hs, psi_hf, sd_maxiter
    )
    sd_error = abs(E_sd - fci) * 1000.0
    psi_sd = build_state(theta_sd, A_sd, psi_hf)

    print(
        f"S+D: E={E_sd:.12f}; err={sd_error:.3f} mHa; "
        f"success={diag_sd['success']}; nit={diag_sd['nit']}; "
        f"|grad|inf={diag_sd['grad_inf']:.3e}",
        flush=True,
    )

    Hpsi_sd = Hs @ psi_sd
    candidates = []
    screen_start = time.time()

    for oc in itertools.combinations(occupied, 3):
        for vi in itertools.combinations(virtual, 3):
            if not high_rank_allowed(oc, vi, args.preserve_sz):
                continue
            generator = triple_generator(oc, vi, nq)
            score = abs(
                np.vdot(psi_sd, Hs @ (generator @ psi_sd))
                - np.vdot(psi_sd, generator @ Hpsi_sd)
            )
            candidates.append((float(score), tuple(oc), tuple(vi), generator))

    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    screen_seconds = time.time() - screen_start

    expected = 164 if args.preserve_sz else 400
    if len(candidates) != expected:
        raise RuntimeError(
            f"Unexpected triple count {len(candidates)}; expected {expected}. "
            "Check HF occupancy and spin-orbital ordering."
        )

    actual_klist = sorted({min(k, len(candidates)) for k in klist})
    if len(candidates) not in actual_klist:
        actual_klist.append(len(candidates))

    print(
        f"triples_screened={len(candidates)}; screen_seconds={screen_seconds:.2f}; "
        f"largest_scores={[round(row[0], 10) for row in candidates[:5]]}",
        flush=True,
    )

    output = {
        "mol": "N2",
        "coordinate_contract": "legacy_raw_numeric",
        "input_separation": args.separation,
        "coords": coords,
        "active_electrons": ae,
        "active_orbitals": ao,
        "n_qubits": nq,
        "fci_fixed_particle": fci,
        "fixed_particle_sector_dim": sector_dim,
        "preserve_sz_high_rank": args.preserve_sz,
        "sd_err_mHa": round(sd_error, 6),
        "sd_optimizer": diag_sd,
        "triple_total": len(candidates),
        "triple_screen_seconds": screen_seconds,
        "sweep": [],
    }

    # Match the original sweep: every K starts from the optimized S+D state.
    for K in actual_klist:
        generators = A_sd + [row[3] for row in candidates[:K]]
        x0 = np.concatenate([theta_sd, np.zeros(K, dtype=float)])

        start = time.time()
        _, energy, diagnostics = optimize(
            generators, x0, Hs, psi_hf, sdt_maxiter
        )
        elapsed = time.time() - start
        error = abs(energy - fci) * 1000.0

        print(
            f"S+D+{K}T: E={energy:.12f}; err={error:.3f} mHa; "
            f"chem={error <= CHEM_MHA}; success={diagnostics['success']}; "
            f"nit={diagnostics['nit']}; |grad|inf={diagnostics['grad_inf']:.3e}; "
            f"seconds={elapsed:.1f}",
            flush=True,
        )

        output["sweep"].append(
            {
                "K": K,
                "energy": energy,
                "err_mHa": round(error, 6),
                "chem": bool(error <= CHEM_MHA),
                "elapsed_seconds": elapsed,
                "optimizer": diagnostics,
            }
        )

    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
