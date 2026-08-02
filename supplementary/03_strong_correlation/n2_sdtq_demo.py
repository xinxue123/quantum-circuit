#!/usr/bin/env python3
"""
Code-aligned N2 S+D -> +Top triples -> +Top quadruples demo without modifying mol_db.py.

Default behaviour follows the released H6 scripts:
- raw numerical separation is passed directly to the legacy molecular interface;
- all 400 triples and 225 quadruples are eligible;
- high-rank generators use the legacy T-T† normalization.

Examples
--------
python n2_sdtq_demo.py 2.50 80 120
python n2_sdtq_demo.py 2.50 80 99 --preserve-sz
python n2_sdtq_demo.py 2.50 1 1 --smoke --check-gradient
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
        description="N2 S+D+T+Q test on the legacy mol_db coordinate path."
    )
    parser.add_argument("separation", nargs="?", type=float, default=2.50)
    parser.add_argument("nt", nargs="?", type=int, default=80)
    parser.add_argument("nq", nargs="?", type=int, default=120)
    parser.add_argument("--preserve-sz", action="store_true")
    parser.add_argument("--check-gradient", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sd-maxiter", type=int, default=None)
    parser.add_argument("--sdt-maxiter", type=int, default=None)
    parser.add_argument("--sdtq-maxiter", type=int, default=None)
    return parser.parse_args()


def build_n2_hamiltonian(raw_separation):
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
    basis = np.fromiter(
        (idx for idx in range(1 << nq) if idx.bit_count() == nelec),
        dtype=np.int64,
    )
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
    gate = (
        qml.SingleExcitation(0.1, wires=list(wires))
        if kind == "S"
        else qml.DoubleExcitation(0.1, wires=list(wires))
    )
    observable_generator = qml.generator(gate, format="observable")
    return (
        1j
        * observable_generator.sparse_matrix(wire_order=range(nq)).tocsr()
    ).astype(np.complex128)


def high_rank_generator(occupied_wires, virtual_wires, nq):
    """Legacy H6 convention: A = T - T†."""
    occupied_wires = tuple(map(int, occupied_wires))
    virtual_wires = tuple(map(int, virtual_wires))

    T = FermiC(virtual_wires[0])
    for wire in virtual_wires[1:]:
        T = T * FermiC(wire)
    for wire in reversed(occupied_wires):
        T = T * FermiA(wire)

    Td = FermiC(occupied_wires[0])
    for wire in occupied_wires[1:]:
        Td = Td * FermiC(wire)
    for wire in reversed(virtual_wires):
        Td = Td * FermiA(wire)

    A = (
        jordan_wigner(T - Td)
        .sparse_matrix(wire_order=range(nq))
        .tocsr()
        .astype(np.complex128)
    )
    antihermitian_error = float(sparse_norm(A.getH() + A))
    if antihermitian_error > 1e-10:
        raise RuntimeError(
            f"{len(occupied_wires)}-fold generator is not anti-Hermitian: "
            f"{antihermitian_error:.3e}"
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
    rows = []
    for idx in range(min(ncheck, len(parameters))):
        xp = parameters.copy()
        xm = parameters.copy()
        xp[idx] += eps
        xm[idx] -= eps
        numeric = (energy_gradient(xp)[0] - energy_gradient(xm)[0]) / (2 * eps)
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
            "ftol": 1e-13,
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


def screen(state, order, keep, occupied, virtual, Hs, nq, preserve_sz):
    Hstate = Hs @ state
    candidates = []
    for oc in itertools.combinations(occupied, order):
        for vi in itertools.combinations(virtual, order):
            if not high_rank_allowed(oc, vi, preserve_sz):
                continue
            generator = high_rank_generator(oc, vi, nq)
            score = abs(
                np.vdot(state, Hs @ (generator @ state))
                - np.vdot(state, generator @ Hstate)
            )
            candidates.append((float(score), tuple(oc), tuple(vi), generator))

    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    actual_keep = min(max(0, int(keep)), len(candidates))
    return [row[3] for row in candidates[:actual_keep]], candidates, actual_keep


def main():
    args = parse_args()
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

    singles, doubles = qml.qchem.excitations(ae, nq)
    generators = [sd_generator("S", wires, nq) for wires in singles]
    generators += [sd_generator("D", wires, nq) for wires in doubles]

    sd_maxiter = args.sd_maxiter or (5 if args.smoke else 1500)
    sdt_maxiter = args.sdt_maxiter or (5 if args.smoke else 1500)
    sdtq_maxiter = args.sdtq_maxiter or (5 if args.smoke else 2000)

    print(
        f"N2 legacy input separation={args.separation:.8f}; coords={coords}; "
        f"ae={ae}; ao={ao}; nq={nq}; fixed-N sector_dim={sector_dim}; "
        f"FCI={fci:.12f}; #S={len(singles)}; #D={len(doubles)}; "
        f"#S+D={len(generators)}; preserve_sz_high_rank={args.preserve_sz}",
        flush=True,
    )

    if args.check_gradient:
        checker = make_energy_gradient(generators, Hs, psi_hf)
        probe = np.zeros(len(generators), dtype=float)
        probe[: min(4, len(probe))] = np.array([0.013, -0.009, 0.006, -0.004])[
            : min(4, len(probe))
        ]
        print(
            "gradient_check="
            + json.dumps(finite_difference_check(checker, probe), indent=2),
            flush=True,
        )

    # S+D
    theta, E_sd, diag_sd = optimize(
        generators, np.zeros(len(generators)), Hs, psi_hf, sd_maxiter
    )
    err_sd = abs(E_sd - fci) * 1000.0
    print(
        f"S+D: E={E_sd:.12f}; err={err_sd:.3f} mHa; "
        f"success={diag_sd['success']}; nit={diag_sd['nit']}; "
        f"|grad|inf={diag_sd['grad_inf']:.3e}",
        flush=True,
    )

    # + triples
    start = time.time()
    state_sd = build_state(theta, generators, psi_hf)
    selected_t, ranked_t, nt_used = screen(
        state_sd, 3, args.nt, occupied, virtual, Hs, nq, args.preserve_sz
    )
    expected_t = 164 if args.preserve_sz else 400
    if len(ranked_t) != expected_t:
        raise RuntimeError(
            f"Unexpected triple count {len(ranked_t)}; expected {expected_t}."
        )

    generators = generators + selected_t
    theta, E_sdt, diag_sdt = optimize(
        generators,
        np.concatenate([theta, np.zeros(nt_used)]),
        Hs,
        psi_hf,
        sdt_maxiter,
    )
    err_sdt = abs(E_sdt - fci) * 1000.0
    triple_seconds = time.time() - start
    print(
        f"S+D+{nt_used}T (of {len(ranked_t)}): E={E_sdt:.12f}; "
        f"err={err_sdt:.3f} mHa; success={diag_sdt['success']}; "
        f"nit={diag_sdt['nit']}; |grad|inf={diag_sdt['grad_inf']:.3e}; "
        f"seconds={triple_seconds:.1f}",
        flush=True,
    )

    # + quadruples
    start = time.time()
    state_sdt = build_state(theta, generators, psi_hf)
    selected_q, ranked_q, nq_used = screen(
        state_sdt, 4, args.nq, occupied, virtual, Hs, nq, args.preserve_sz
    )
    expected_q = 99 if args.preserve_sz else 225
    if len(ranked_q) != expected_q:
        raise RuntimeError(
            f"Unexpected quadruple count {len(ranked_q)}; expected {expected_q}."
        )

    generators = generators + selected_q
    theta, E_sdtq, diag_sdtq = optimize(
        generators,
        np.concatenate([theta, np.zeros(nq_used)]),
        Hs,
        psi_hf,
        sdtq_maxiter,
    )
    err_sdtq = abs(E_sdtq - fci) * 1000.0
    quad_seconds = time.time() - start

    print(
        f"S+D+{nt_used}T+{nq_used}Q (of {len(ranked_q)}): "
        f"E={E_sdtq:.12f}; err={err_sdtq:.3f} mHa; "
        f"chem={err_sdtq <= CHEM_MHA}; success={diag_sdtq['success']}; "
        f"nit={diag_sdtq['nit']}; |grad|inf={diag_sdtq['grad_inf']:.3e}; "
        f"seconds={quad_seconds:.1f}",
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
        "sd_err_mHa": round(err_sd, 6),
        "triples_requested": args.nt,
        "triples_used": nt_used,
        "triple_total": len(ranked_t),
        "sdt_err_mHa": round(err_sdt, 6),
        "quadruples_requested": args.nq,
        "quadruples_used": nq_used,
        "quadruple_total": len(ranked_q),
        "final_err_mHa": round(err_sdtq, 6),
        "chem_acc": bool(err_sdtq <= CHEM_MHA),
        "sd_optimizer": diag_sd,
        "sdt_optimizer": diag_sdt,
        "sdtq_optimizer": diag_sdtq,
        "triple_stage_seconds": triple_seconds,
        "quad_stage_seconds": quad_seconds,
    }
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
