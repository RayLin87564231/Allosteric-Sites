"""Unit tests for submissions/coherent_damped_allostery/elastic_network.py."""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.linalg import eigvalsh

from evalpipe.invariance import make_se3_permuted_bundle
from evalpipe.models import ResolutionTier
from evalpipe.testing import build_synthetic_test_structure

from .elastic_network import build_elastic_stiffness


class _ForbiddenHeavyAtomList(list):
    """Spy list that raises AssertionError if accessed on Tier R3."""

    def __getitem__(self, index: object) -> object:
        raise AssertionError("Tier R3 must never read heavy_atoms_by_idx.")

    def __iter__(self) -> object:
        raise AssertionError("Tier R3 must never iterate over heavy_atoms_by_idx.")


def test_elastic_network_factorization_and_13_angle_stiffening() -> None:
    struct, graph, _ = build_synthetic_test_structure(n_residues=24, resolution_tier=ResolutionTier.R1)
    sys3 = build_elastic_stiffness(struct, graph)

    assert sys3.n_residues == 24
    assert sys3.n_edges > 0
    assert sys3.n_components == 1
    assert sys3.H_3D.shape == (72, 72)

    recon = (sys3.B_3D @ sys3.B_3D.T).toarray()
    assert float(np.max(np.abs(sys3.H_3D - recon))) <= 1e-12
    assert float(np.max(np.abs(sys3.H_3D - sys3.H_3D.T))) <= 1e-14

    evals = eigvalsh(sys3.H_3D)
    assert evals[0] >= -1e-9 * float(evals[-1])
    # Exact 6 rigid-body zero modes (3 translations + 3 rotations) on connected 3D network
    n_zero = int(np.sum(evals <= 1e-10 * float(evals[-1])))
    assert n_zero == 6

    # Verify intra-chain 1-3 chord edges (d_bb == 2) are present on R1/R2
    d_bb_edges = sys3.d_bb[sys3.edge_u, sys3.edge_v]
    assert bool(np.any(d_bb_edges == 2.0))


def test_elastic_network_se3_and_permutation_spectral_invariance() -> None:
    struct, graph, _ = build_synthetic_test_structure(n_residues=20, resolution_tier=ResolutionTier.R1)
    sys1 = build_elastic_stiffness(struct, graph)

    s_perm, g_perm, *_ = make_se3_permuted_bundle(struct, graph, rot_idx=0, seed=99)
    sys2 = build_elastic_stiffness(s_perm, g_perm)

    ev1 = eigvalsh(sys1.H_3D)
    ev2 = eigvalsh(sys2.H_3D)
    assert float(np.max(np.abs(ev1 - ev2))) <= 1e-9


def test_elastic_network_r3_strict_ca_purity() -> None:
    struct_r3, graph_r3, _ = build_synthetic_test_structure(n_residues=18, resolution_tier=ResolutionTier.R3)
    sys_ref = build_elastic_stiffness(struct_r3, graph_r3)
    assert sys_ref.heavy_atom_edge_count == 0

    poisoned = dataclasses.replace(
        struct_r3,
        heavy_atoms_by_idx=_ForbiddenHeavyAtomList(struct_r3.heavy_atoms_by_idx),
        cb_coords=struct_r3.cb_coords + 999.0,
        rsasa_array=np.full_like(struct_r3.rsasa_array, 1.99),
    )
    sys_poison = build_elastic_stiffness(poisoned, graph_r3)
    assert sys_poison.heavy_atom_edge_count == 0
    assert float(np.max(np.abs(sys_ref.H_3D - sys_poison.H_3D))) == 0.0
