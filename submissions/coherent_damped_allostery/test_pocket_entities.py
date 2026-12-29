"""Unit tests for submissions/coherent_damped_allostery/pocket_entities.py."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.spatial.transform import Rotation

from evalpipe.hygiene import CleanedStructure
from evalpipe.models import ResidueInfo, ResolutionTier
from evalpipe.testing import build_synthetic_test_structure

from .pocket_entities import (
    extract_delaunay_dual_pockets,
    project_pocket_scores_sqrt_share,
)


class _ForbiddenHeavyAtomList(list):
    def __getitem__(self, index: object) -> object:
        raise AssertionError("Tier R3 must never read heavy_atoms_by_idx.")

    def __iter__(self) -> object:
        raise AssertionError("Tier R3 must never iterate over heavy_atoms_by_idx.")


def _make_shell_cavity_structure(
    tier: ResolutionTier = ResolutionTier.R1,
    *,
    seed: int = 7,
) -> CleanedStructure:
    """Build a synthetic 3D globular shell surrounding a ~4.5 A concave cavity."""
    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    for radius, count in ((6.2, 28), (10.2, 36)):
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for k in range(count):
            y = 1.0 - (2.0 * k) / float(count - 1)
            r_xy = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden * k
            vec = np.array([math.cos(theta) * r_xy, y, math.sin(theta) * r_xy], dtype=np.float64)
            if vec[0] > 0.78 and radius < 7.0:
                continue
            pts.append(radius * vec + rng.normal(0.0, 0.15, size=3))

    n = len(pts)
    ca = np.asarray(pts, dtype=np.float64)
    cb = ca + np.array([0.6, -0.4, 0.3], dtype=np.float64)
    aa_cycle = ["TRP", "PHE", "LEU", "VAL", "ALA", "ASP", "LYS", "SER"]
    diff = ca[:, None, :] - ca[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dmat, 0.0)
    nbrs = np.sum((dmat > 0.0) & (dmat <= 10.0), axis=1).astype(np.int32)

    residues = [
        ResidueInfo(
            key=f"A:{i + 1}",
            chain="A",
            auth_seq_id=i + 1,
            ins_code="",
            comp=aa_cycle[i % len(aa_cycle)],
            ca_xyz=(float(ca[i, 0]), float(ca[i, 1]), float(ca[i, 2])),
            cb_or_centroid_xyz=(float(cb[i, 0]), float(cb[i, 1]), float(cb[i, 2])),
            ca_b=20.0,
            z_b=0.0,
            rsasa=0.35,
            ca_neighbors_10a=int(nbrs[i]),
        )
        for i in range(n)
    ]
    heavy: list[list[tuple[str, str, np.ndarray]]] = []
    for i in range(n):
        if tier == ResolutionTier.R3:
            heavy.append([])
        else:
            heavy.append(
                [
                    ("N", "N", ca[i] + np.array([-0.5, 0.2, 0.1])),
                    ("CA", "C", ca[i].copy()),
                    ("C", "C", ca[i] + np.array([0.5, -0.2, 0.1])),
                    ("O", "O", ca[i] + np.array([0.7, -0.4, 0.5])),
                    ("CB", "C", cb[i].copy()),
                ]
            )

    return CleanedStructure(
        pdb_id="CAV1",
        cif_path="<synthetic-cavity>",
        chains=["A"],
        method="X-RAY DIFFRACTION",
        resolution_A=1.8,
        title="Synthetic cavity",
        resolution_tier=tier,
        b_factor_valid=True,
        b_factor_reason="valid_xray",
        stripped_het_counts={},
        residues=residues,
        ca_coords=ca,
        cb_coords=cb,
        rsasa_array=np.full(n, 0.35, dtype=np.float64),
        ca_neighbors_10a_array=nbrs,
        z_b_array=np.zeros(n, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx={r.key: i for i, r in enumerate(residues)},
        heavy_atoms_by_idx=heavy,
    )


def test_pocket_extraction_properties_and_zero_net_force_dipole() -> None:
    struct = _make_shell_cavity_structure(ResolutionTier.R1)
    pockets = extract_delaunay_dual_pockets(struct)
    assert len(pockets) >= 1

    n = len(struct.residues)
    for pk in pockets:
        assert len(pk.lining) >= 2
        assert pk.vol_A3 > 0.0
        assert 0.0 < pk.bar_chi <= 1.0
        assert pk.a_bal >= pk.a_geom > 0.0
        assert pk.b_unit.shape == (3 * n,)
        b_norm = float(np.linalg.norm(pk.b_unit))
        assert math.isclose(b_norm, 1.0, abs_tol=1e-11) or b_norm == 0.0
        net_force = np.sum(pk.b_unit.reshape(n, 3), axis=0)
        assert float(np.linalg.norm(net_force)) <= 1e-11


def test_pocket_se3_large_translation_invariance() -> None:
    struct = _make_shell_cavity_structure(ResolutionTier.R1)
    p1 = extract_delaunay_dual_pockets(struct)
    assert len(p1) >= 1
    s1 = project_pocket_scores_sqrt_share(p1, np.asarray([p.a_bal for p in p1]), len(struct.residues))

    rng = np.random.default_rng(123)
    R = Rotation.random(random_state=rng).as_matrix()
    t = np.array([1.2e4, -0.8e4, 0.9e4], dtype=np.float64)
    ca_r = struct.ca_coords @ R.T + t[None, :]
    cb_r = struct.cb_coords @ R.T + t[None, :]
    ha_r = [[(an, el, xyz @ R.T + t) for an, el, xyz in atoms] for atoms in struct.heavy_atoms_by_idx]
    struct_r = dataclasses.replace(struct, ca_coords=ca_r, cb_coords=cb_r, heavy_atoms_by_idx=ha_r)

    p2 = extract_delaunay_dual_pockets(struct_r)
    assert len(p2) == len(p1)
    s2 = project_pocket_scores_sqrt_share(p2, np.asarray([p.a_bal for p in p2]), len(struct.residues))
    assert float(np.max(np.abs(s1 - s2))) <= 1e-10


def test_pocket_r3_purity_and_degenerate_inputs() -> None:
    struct_r3 = _make_shell_cavity_structure(ResolutionTier.R3)
    p_ref = extract_delaunay_dual_pockets(struct_r3)
    assert len(p_ref) >= 1

    poisoned = dataclasses.replace(
        struct_r3,
        heavy_atoms_by_idx=_ForbiddenHeavyAtomList(struct_r3.heavy_atoms_by_idx),
        cb_coords=struct_r3.cb_coords + 500.0,
    )
    p_poison = extract_delaunay_dual_pockets(poisoned)
    assert len(p_poison) == len(p_ref)
    for a, b in zip(p_ref, p_poison, strict=True):
        assert a.lining == b.lining
        assert math.isclose(a.a_bal, b.a_bal, abs_tol=1e-12)

    tiny, _, _ = build_synthetic_test_structure(n_residues=6, resolution_tier=ResolutionTier.R3)
    collinear_ca = np.column_stack([np.arange(6, dtype=np.float64) * 3.8, np.zeros(6), np.zeros(6)])
    tiny_col = dataclasses.replace(tiny, ca_coords=collinear_ca)
    assert extract_delaunay_dual_pockets(tiny_col) == []
