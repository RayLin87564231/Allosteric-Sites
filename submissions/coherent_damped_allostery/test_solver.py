"""Contract, invariance, dynamic-loading, and R3-purity tests for coherent_damped_allostery."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from evalpipe.contract import AllostericSolver
from evalpipe.invariance import make_se3_permuted_bundle
from evalpipe.models import ResolutionTier
from evalpipe.runner import load_solver
from evalpipe.testing import (
    assert_se3_permutation_invariance,
    assert_solver_contract,
    build_synthetic_test_structure,
)

_SOLVER_FILE = (Path(__file__).resolve().parent / "solver.py").as_posix()

_FINALIST_SPECS: tuple[tuple[str, str, str, str, bool], ...] = (
    (
        "CoherentDampedAllosteryBlindSolver",
        "cda_gw_rsasa_blind",
        "H-CQ",
        "5B_Early_FTQC",
        False,
    ),
    (
        "ClassicalDiffusiveAllosteryBlindSolver",
        "cda_cldiff_blind",
        "H-CC",
        "classical_cpu_gpu",
        False,
    ),
    (
        "HingeCoherentAllosteryBlindSolver",
        "cda_hinge_clstat_blind",
        "H-CC",
        "classical_cpu_gpu",
        False,
    ),
    (
        "CoherentDampedAllosterySeededSolver",
        "cda_gw_rsasa_seeded",
        "H-CQ",
        "5B_Early_FTQC",
        True,
    ),
)


class _ForbiddenHeavyAtomList(list):
    def __getitem__(self, index: object) -> object:
        raise AssertionError("Tier R3 solver must never read heavy_atoms_by_idx.")

    def __iter__(self) -> object:
        raise AssertionError("Tier R3 solver must never iterate over heavy_atoms_by_idx.")


@pytest.mark.parametrize(
    ("cls_name", "expected_name", "expected_subtype", "expected_tier", "expected_seeded"),
    _FINALIST_SPECS,
)
def test_finalist_metadata_and_contract(
    cls_name: str,
    expected_name: str,
    expected_subtype: str,
    expected_tier: str,
    expected_seeded: bool,
) -> None:
    solver, _ = load_solver(f"{_SOLVER_FILE}:{cls_name}")
    assert isinstance(solver, AllostericSolver)
    meta = solver.metadata
    assert meta.solver_name == expected_name
    assert meta.taxonomy_group == "hybrid"
    assert meta.hybrid_subtype == expected_subtype
    assert meta.hardware_tier == expected_tier
    assert meta.uses_orthosteric_seed is expected_seeded
    assert meta.uses_external_ml is False
    assert meta.r3_policy == "native_ca"
    assert meta.invariance_mode == "strict_deterministic"
    if expected_subtype == "H-CQ":
        assert meta.quantum_execution_mode == "subspace_reference_sim"
        assert meta.hardware_provenance is not None
        assert meta.hardware_provenance.get("opaque_multi_qubit_unitary") is False
    else:
        assert meta.quantum_execution_mode is None

    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=True,
    )


@pytest.mark.parametrize("cls_name", [spec[0] for spec in _FINALIST_SPECS])
def test_finalist_se3_and_permutation_invariance(cls_name: str) -> None:
    solver, _ = load_solver(f"{_SOLVER_FILE}:{cls_name}")
    score_drift, cmat_drift = assert_se3_permutation_invariance(
        solver,
        require_connectivity_matrix=True,
    )
    assert score_drift <= 1e-6
    assert cmat_drift is not None and cmat_drift <= 1e-6


@pytest.mark.parametrize("cls_name", [spec[0] for spec in _FINALIST_SPECS])
def test_finalist_r3_canonical_and_permuted_zero_heavy_atom_touch(cls_name: str) -> None:
    solver, _ = load_solver(f"{_SOLVER_FILE}:{cls_name}")
    struct_r3, graph_r3, ortho = build_synthetic_test_structure(n_residues=20, resolution_tier=ResolutionTier.R3)

    # 1. Canonical R3 order with spy heavy_atoms_by_idx and poisoned cb_coords/rsasa_array
    out_ref = solver.solve(struct_r3, graph_r3, ortho, seed=42)
    poisoned_canon = dataclasses.replace(
        struct_r3,
        heavy_atoms_by_idx=_ForbiddenHeavyAtomList(struct_r3.heavy_atoms_by_idx),
        cb_coords=struct_r3.cb_coords + 777.0,
        rsasa_array=np.full_like(struct_r3.rsasa_array, 1.9),
    )
    out_canon = solver.solve(poisoned_canon, graph_r3, ortho, seed=42)
    assert float(np.max(np.abs(np.asarray(out_ref.residue_scores) - np.asarray(out_canon.residue_scores)))) == 0.0
    assert out_canon.compute_breakdown is not None
    assert out_canon.compute_breakdown["heavy_atom_edge_count"] == 0

    # 2. Permuted + rotated R3 order with spy heavy_atoms_by_idx
    s_perm, g_perm, *_ = make_se3_permuted_bundle(struct_r3, graph_r3, rot_idx=0, seed=88)
    poisoned_perm = dataclasses.replace(
        s_perm,
        heavy_atoms_by_idx=_ForbiddenHeavyAtomList(s_perm.heavy_atoms_by_idx),
        cb_coords=s_perm.cb_coords + 777.0,
        rsasa_array=np.full_like(s_perm.rsasa_array, 1.9),
    )
    out_perm = solver.solve(poisoned_perm, g_perm, ortho, seed=42)
    perm_map = dict(zip(out_perm.residue_keys, out_perm.residue_scores, strict=True))
    aligned_scores = np.asarray([perm_map[k] for k in out_ref.residue_keys], dtype=np.float64)
    assert float(np.max(np.abs(np.asarray(out_ref.residue_scores) - aligned_scores))) <= 1e-6
