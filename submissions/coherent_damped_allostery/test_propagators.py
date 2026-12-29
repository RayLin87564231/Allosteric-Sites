"""Unit tests for submissions/coherent_damped_allostery/propagators.py."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from evalpipe.models import ResolutionTier
from evalpipe.testing import build_synthetic_test_structure

from .elastic_network import build_elastic_stiffness
from .pocket_entities import extract_delaunay_dual_pockets
from .propagators import (
    compute_cldiff_response,
    compute_clstat_hinge_response,
    compute_gw_rsasa_response,
    compute_pocket_distal_escape,
    compute_seeded_cbar_pocket_scores,
    compute_solvent_damping,
    decompose_h3d,
    estimate_oscillator3d_resources,
    group_degenerate_modes,
    lin_moreau_detrend,
    normalize_self_return_linear,
    solve_macroscopic_clocks,
)


def test_lin_moreau_c2_half_decimal_symmetry() -> None:
    dmat = np.array(
        [
            [0.0, 3.8000000005, 14.0, 14.0],
            [3.8000000005, 0.0, 14.0, 14.0],
            [14.0, 14.0, 0.0, 3.8000000005],
            [14.0, 14.0, 3.8000000005, 0.0],
        ],
        dtype=np.float64,
    )
    M = np.array(
        [
            [1.0, 0.7, 0.25, 0.25],
            [0.7, 1.0, 0.25, 0.25],
            [0.25, 0.25, 1.0, 0.7],
            [0.25, 0.25, 0.7, 1.0],
        ],
        dtype=np.float64,
    )
    C = lin_moreau_detrend(M, dmat)
    assert float(np.max(np.abs(C - C.T))) == 0.0
    assert float(np.max(np.abs(np.diag(C)))) == 0.0
    perm = [2, 3, 0, 1]
    C_perm = lin_moreau_detrend(M[np.ix_(perm, perm)], dmat[np.ix_(perm, perm)])
    assert float(np.max(np.abs(C[np.ix_(perm, perm)] - C_perm))) == 0.0


def test_propagators_symmetry_clocks_and_r3_damping() -> None:
    struct, graph, _ = build_synthetic_test_structure(n_residues=24, resolution_tier=ResolutionTier.R1)
    system = build_elastic_stiffness(struct, graph)
    decomp = decompose_h3d(system.H_3D)
    clocks = solve_macroscopic_clocks(decomp, struct.ca_coords)

    assert clocks.kappa_bal > 0.0
    assert clocks.kappa_cl > 0.0
    assert clocks.rho_bal > 0.0

    pockets = extract_delaunay_dual_pockets(struct)
    W_gw, C_gw = compute_gw_rsasa_response(pockets, struct, system, decomp, clocks.kappa_bal)
    W_cd, C_cd = compute_cldiff_response(pockets, decomp, clocks.kappa_cl, struct.ca_dmat)
    W_st, b_h, C_st = compute_clstat_hinge_response(pockets, struct, system, decomp)

    for mat in (C_gw, C_cd, C_st):
        assert mat.shape == (24, 24)
        assert bool(np.all(np.isfinite(mat)))
        assert float(np.max(np.abs(mat - mat.T))) <= 1e-12
        assert float(np.max(np.abs(np.diag(mat)))) == 0.0

    for W in (W_gw, W_cd, W_st):
        assert W.shape == (len(pockets), 24)
        ed = compute_pocket_distal_escape(W, pockets, struct.ca_dmat)
        assert ed.shape == (len(pockets),)
        assert bool(np.all((ed >= 0.0) & (ed <= 1.0)))

    assert b_h.shape == (len(pockets),)
    assert bool(np.all(b_h >= 0.0))

    cbar = compute_seeded_cbar_pocket_scores(pockets, C_gw, [0, 1, 2])
    assert cbar.shape == (len(pockets),)
    assert bool(np.all(cbar >= 0.0))

    struct_r3, _, _ = build_synthetic_test_structure(n_residues=16, resolution_tier=ResolutionTier.R3)
    g1 = compute_solvent_damping(struct_r3, 2.5)
    g2 = compute_solvent_damping(dataclasses.replace(struct_r3, rsasa_array=np.full(16, 1.8)), 2.5)
    assert float(np.max(np.abs(g1 - g2))) == 0.0


def test_group_degenerate_modes_and_self_return_normalization() -> None:
    w = np.array([1.0, 1.0 + 1e-7, 2.5, 4.0, 4.0 + 1e-8, 4.0 + 2e-8], dtype=np.float64)
    assert group_degenerate_modes(w, rel_tol=1e-5) == [(0, 2), (2, 3), (3, 6)]

    M = np.array([[4.0, 2.0, 1.0], [2.0, 9.0, 3.0], [1.0, 3.0, 16.0]], dtype=np.float64)
    N = normalize_self_return_linear(M)
    assert math.isclose(N[0, 1], 2.0 / 6.0, abs_tol=1e-12)
    assert math.isclose(N[1, 2], 3.0 / 12.0, abs_tol=1e-12)
    assert float(np.max(np.abs(np.diag(N)))) == 0.0


def test_oscillator3d_resource_accounting_pigeonhole_bounds() -> None:
    for n_res, n_edges in ((4, 6), (50, 210), (300, 1450), (700, 2790), (2000, 9600)):
        res = estimate_oscillator3d_resources(n_res, n_edges, trotter_steps=10)
        assert res["opaque_multi_qubit_unitary"] is False
        assert res["gate_basis"] == ["rz", "sx", "x", "cx"]
        assert res["data_loading_2q_gates"] + res["evolution_2q_gates"] == res["n_2q_gates"]
        pigeonhole_lb = math.ceil(res["n_2q_gates"] / max(1, res["n_qubits"] // 2))
        assert pigeonhole_lb <= res["depth_2q"] <= res["n_2q_gates"]
