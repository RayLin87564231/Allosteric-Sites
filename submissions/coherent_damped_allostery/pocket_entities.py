"""Watertight Delaunay dual-graph pocket entity extraction and sqrt-share residue projection.

Extracts connected concave alpha-sphere pockets directly from the Voronoi/Delaunay dual graph
(``tri.neighbors``) with zero Euclidean clustering radius hyperparameter:
  - Tier R1: sorted heavy atoms, offset 0.0 A;
  - Tier R2: residue C-beta centroids, offset +1.54 A (Csp3-Csp3 single-bond length);
  - Tier R3: strictly C-alpha coordinates, offset +1.54 A (zero heavy-atom or C-beta access).

Each pocket entity carries its zero-parameter balanced thermodynamic receptivity ``A_bal``
(concavity-weighted water-equivalent volume times ``1 + log1p(max(0, mean_desolv_kt))`` via
Wimley-White water-to-octanol transfer free energies) and its volume-weighted zero-net-force
3D breathing dipole vector ``b_unit``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

from evalpipe.hygiene import CleanedStructure
from evalpipe.models import ResolutionTier

if not __package__:
    _submissions_root = str(Path(__file__).resolve().parent.parent)
    if _submissions_root not in sys.path:
        sys.path.insert(0, _submissions_root)
    from coherent_damped_allostery.constants import (
        ALPHA_SPHERE_R_MAX_A,
        ALPHA_SPHERE_R_MIN_A,
        CAVITATION_SHELL_R_A,
        CC_SINGLE_BOND_A,
        KBT_310_KCAL,
        WATER_VOL_310K_A3,
        WIMLEY_WHITE_WOCT_KCAL,
        normalize_aa3,
    )
else:
    from .constants import (
        ALPHA_SPHERE_R_MAX_A,
        ALPHA_SPHERE_R_MIN_A,
        CAVITATION_SHELL_R_A,
        CC_SINGLE_BOND_A,
        KBT_310_KCAL,
        WATER_VOL_310K_A3,
        WIMLEY_WHITE_WOCT_KCAL,
        normalize_aa3,
    )


@dataclass(frozen=True)
class PocketEntity:
    """Connected concave Delaunay dual-graph pocket entity."""

    lining: tuple[int, ...]
    res_vol: dict[int, float]
    n_spheres: int
    vol_A3: float
    bar_chi: float
    a_geom: float
    a_bal: float
    b_unit: np.ndarray


def extract_delaunay_dual_pockets(structure: CleanedStructure) -> list[PocketEntity]:
    """Extract canonical watertight Delaunay dual-graph pocket entities.

    Coordinates are centroid-shifted prior to Delaunay tessellation to preserve
    machine-precision SE(3) translation invariance even under large rigid shifts.
    Pockets are canonically sorted by ``(lining, n_spheres)`` for deterministic
    permutation invariance.
    """
    n = len(structure.residues)
    if n < 4:
        return []

    tier = structure.resolution_tier
    ca_orig = np.asarray(structure.ca_coords, dtype=np.float64)

    if tier == ResolutionTier.R3:
        pts_raw = ca_orig
        atom_res = np.arange(n, dtype=np.int64)
        off = CC_SINGLE_BOND_A
    elif tier == ResolutionTier.R2:
        pts_raw = np.asarray(structure.cb_coords, dtype=np.float64)
        atom_res = np.arange(n, dtype=np.int64)
        off = CC_SINGLE_BOND_A
    else:
        pts_list: list[np.ndarray] = []
        res_list: list[int] = []
        for i in range(n):
            atoms = sorted(
                structure.heavy_atoms_by_idx[i],
                key=lambda item: (item[0].strip().upper(), item[1].strip().upper()),
            )
            for _, _, xyz in atoms:
                pts_list.append(np.asarray(xyz, dtype=np.float64))
                res_list.append(i)
        if len(pts_list) < 4:
            return []
        pts_raw = np.asarray(pts_list, dtype=np.float64)
        atom_res = np.asarray(res_list, dtype=np.int64)
        off = 0.0

    r_min = ALPHA_SPHERE_R_MIN_A + off
    r_max = ALPHA_SPHERE_R_MAX_A + off
    shell_r = CAVITATION_SHELL_R_A + off

    centroid = np.mean(pts_raw, axis=0, keepdims=True)
    pts_c = pts_raw - centroid
    ca_c = ca_orig - centroid

    try:
        tri = Delaunay(pts_c)
    except QhullError:
        return []

    simplices = np.asarray(tri.simplices, dtype=np.int64)
    neighbors = np.asarray(tri.neighbors, dtype=np.int64)
    n_simp = int(simplices.shape[0])
    if n_simp == 0:
        return []

    P = pts_c[simplices]
    p0 = P[:, 0, :]
    D = P[:, 1:, :] - p0[:, None, :]
    rhs = 0.5 * np.sum(D * D, axis=2)
    max_len = np.max(np.linalg.norm(D, axis=2), axis=1)
    det = np.linalg.det(D)
    valid_det = (max_len > 1e-9) & (np.abs(det) > 1e-9 * (max_len**3))

    radii = np.full(n_simp, np.nan, dtype=np.float64)
    centers = np.zeros((n_simp, 3), dtype=np.float64)
    vol_tet = np.zeros(n_simp, dtype=np.float64)
    if np.any(valid_det):
        u = np.linalg.solve(D[valid_det], rhs[valid_det][..., None])[..., 0]
        radii[valid_det] = np.linalg.norm(u, axis=1)
        centers[valid_det] = p0[valid_det] + u
        vol_tet[valid_det] = np.abs(det[valid_det]) / 6.0

    in_band = valid_det & np.isfinite(radii) & (radii >= r_min) & (radii <= r_max)
    cand_ids = np.flatnonzero(in_band)
    if cand_ids.size == 0:
        return []

    nbr_lists = cKDTree(ca_c).query_ball_point(centers[cand_ids], r=shell_r)
    valid_mask = np.zeros(n_simp, dtype=bool)
    chi_all = np.zeros(n_simp, dtype=np.float64)
    lining_map: dict[int, list[int]] = {}

    for loc_i, s_id in enumerate(cand_ids.tolist()):
        nbrs = nbr_lists[loc_i]
        if not nbrs:
            continue
        vecs = ca_c[nbrs] - centers[s_id]
        norms = np.linalg.norm(vecs, axis=1)
        v_ok = norms > 1e-9
        if not np.any(v_ok):
            continue
        u_hat = vecs[v_ok] / norms[v_ok, None]
        chi = 1.0 - 2.0 * float(np.linalg.norm(np.mean(u_hat, axis=0)))
        if chi <= 0.0:
            continue
        lining = sorted({int(atom_res[int(v)]) for v in simplices[s_id]})
        if len(lining) < 2:
            continue
        valid_mask[s_id] = True
        chi_all[s_id] = chi
        lining_map[s_id] = lining

    v_ids = np.flatnonzero(valid_mask)
    m_v = int(v_ids.size)
    if m_v == 0:
        return []

    # Watertight Delaunay dual-graph adjacency strictly inside valid spheres
    id_to_local = np.full(n_simp, -1, dtype=np.int64)
    id_to_local[v_ids] = np.arange(m_v, dtype=np.int64)
    rows: list[int] = []
    cols: list[int] = []
    for loc_u, s_id in enumerate(v_ids.tolist()):
        for nb in neighbors[s_id].tolist():
            if nb >= 0:
                loc_v = int(id_to_local[nb])
                if loc_v >= 0:
                    rows.append(loc_u)
                    cols.append(loc_v)
    if rows:
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(m_v, m_v))
        n_comp, comp_labels = connected_components(adj, directed=False)
    else:
        n_comp = m_v
        comp_labels = np.arange(m_v, dtype=np.int64)

    woct_kt = np.asarray(
        [-float(WIMLEY_WHITE_WOCT_KCAL.get(normalize_aa3(res.comp), 0.0)) / KBT_310_KCAL for res in structure.residues],
        dtype=np.float64,
    )

    pockets: list[PocketEntity] = []
    for cid in range(n_comp):
        loc_idx = np.flatnonzero(comp_labels == cid)
        s_ids = v_ids[loc_idx]
        v_sub = vol_tet[s_ids]
        chi_sub = chi_all[s_ids]
        v_tot = float(np.sum(v_sub))
        if v_tot <= 1e-12:
            continue
        bar_chi = float(np.sum(v_sub * chi_sub) / v_tot)

        b_raw = np.zeros(3 * n, dtype=np.float64)
        res_vol: dict[int, float] = {}
        for s_id in s_ids.tolist():
            lin = lining_map[s_id]
            vt = float(vol_tet[s_id])
            vecs_l = ca_c[lin] - centers[s_id]
            norms_l = np.maximum(np.linalg.norm(vecs_l, axis=1), 1e-9)
            ehat = vecs_l / norms_l[:, None]
            bv = (ehat - np.mean(ehat, axis=0, keepdims=True)) / float(len(lin))
            v_sh = vt / float(len(lin))
            for l_pos, r_i in enumerate(lin):
                base = 3 * r_i
                b_raw[base : base + 3] += vt * bv[l_pos]
                res_vol[r_i] = res_vol.get(r_i, 0.0) + v_sh

        lining_tuple = tuple(sorted(res_vol.keys()))
        if len(lining_tuple) < 2:
            continue

        b_norm = float(np.linalg.norm(b_raw))
        b_unit = (b_raw / b_norm) if b_norm > 1e-12 else np.zeros(3 * n, dtype=np.float64)

        lin_arr = np.asarray(lining_tuple, dtype=np.int64)
        mean_desolv = float(np.mean(woct_kt[lin_arr]))
        a_geom = bar_chi * (v_tot / WATER_VOL_310K_A3)
        a_bal = a_geom * (1.0 + math.log1p(max(0.0, mean_desolv)))

        pockets.append(
            PocketEntity(
                lining=lining_tuple,
                res_vol=res_vol,
                n_spheres=int(s_ids.size),
                vol_A3=v_tot,
                bar_chi=bar_chi,
                a_geom=a_geom,
                a_bal=a_bal,
                b_unit=b_unit,
            )
        )

    pockets.sort(key=lambda pk: (pk.lining, pk.n_spheres))
    return pockets


def project_pocket_scores_sqrt_share(
    pockets: Sequence[PocketEntity],
    pocket_scores: np.ndarray,
    n_residues: int,
) -> np.ndarray:
    """Project pocket-entity scores to residues via volume-share ``sqrt(v_i / V_c)`` weighting."""
    out = np.zeros(int(n_residues), dtype=np.float64)
    scores_arr = np.asarray(pocket_scores, dtype=np.float64)
    for pi, pk in enumerate(pockets):
        val = float(scores_arr[pi])
        v_tot = max(math.fsum(pk.res_vol.values()), 1e-12)
        for ri, v_sh in pk.res_vol.items():
            cand = val * math.sqrt(v_sh / v_tot)
            if cand > out[ri]:
                out[ri] = cand
    return out


__all__ = [
    "PocketEntity",
    "extract_delaunay_dual_pockets",
    "project_pocket_scores_sqrt_share",
]
