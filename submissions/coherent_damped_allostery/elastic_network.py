"""Native 3D vectorial elastic network stiffness builder across resolution tiers R1, R2, and R3.

Constructs a positive-semidefinite 3N x 3N dynamical stiffness matrix ``H_3D = B_3D @ B_3D.T``
using smooth Hinsen-MJ96 C-beta packing, zero-parameter sp2 peptide-plane backbone hydrogen
bonds, DREIDING covalent backbone springs, and exact intra-chain DREIDING 1-3 bond-angle chord
stiffness (eliminating pin-joint floppy chains) on Tiers R1 and R2. On Tier R3, evaluates the
strictly C-alpha-only continuous Hinsen (2000) Eq. (25) spring law without touching heavy-atom
coordinates, C-beta coordinates, or solvent accessibility arrays.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import cKDTree

from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

if not __package__:
    _submissions_root = str(Path(__file__).resolve().parent.parent)
    if _submissions_root not in sys.path:
        sys.path.insert(0, _submissions_root)
    from coherent_damped_allostery.constants import (
        AA3_TO_MJ96_IDX,
        BACKBONE_ACCEPTOR_ATOMS,
        DREIDING_D_HB,
        DREIDING_HB_CUTOFF_A,
        DREIDING_K_BB,
        DREIDING_K_THETA_SERIES3,
        DREIDING_R_HB,
        HINSEN_CIS_FLOOR_KCAL_A2,
        HINSEN_CUTOFF_A,
        HINSEN_LINEAR_INTERCEPT,
        HINSEN_LINEAR_SLOPE,
        HINSEN_POWER_COEFF,
        HINSEN_SWITCH_A,
        KJ_NM2_TO_KCAL_A2,
        MJ96_MODULATION_MATRIX,
        PEPTIDE_R_NH,
        normalize_aa3,
    )
else:
    from .constants import (
        AA3_TO_MJ96_IDX,
        BACKBONE_ACCEPTOR_ATOMS,
        DREIDING_D_HB,
        DREIDING_HB_CUTOFF_A,
        DREIDING_K_BB,
        DREIDING_K_THETA_SERIES3,
        DREIDING_R_HB,
        HINSEN_CIS_FLOOR_KCAL_A2,
        HINSEN_CUTOFF_A,
        HINSEN_LINEAR_INTERCEPT,
        HINSEN_LINEAR_SLOPE,
        HINSEN_POWER_COEFF,
        HINSEN_SWITCH_A,
        KJ_NM2_TO_KCAL_A2,
        MJ96_MODULATION_MATRIX,
        PEPTIDE_R_NH,
        normalize_aa3,
    )


@dataclass(frozen=True)
class StiffnessSystem3D:
    """Assembled native 3D vectorial mechanical network for a biological assembly."""

    n_residues: int
    n_edges: int
    resolution_tier: ResolutionTier
    heavy_atom_edge_count: int
    n_components: int
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_k: np.ndarray
    B_3D: csc_matrix
    A_inc: csc_matrix
    H_3D: np.ndarray
    d_bb: np.ndarray


def canonical_residue_order(structure: CleanedStructure) -> np.ndarray:
    """Return permutation indices sorting residues canonically by biological identity."""
    n = len(structure.residues)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    order = sorted(
        range(n),
        key=lambda idx: (
            structure.residues[idx].chain,
            int(structure.residues[idx].auth_seq_id),
            structure.residues[idx].ins_code,
            structure.residues[idx].key,
        ),
    )
    return np.asarray(order, dtype=np.int64)


def _compute_backbone_hop_distances(
    structure: CleanedStructure,
    bb_mask: np.ndarray,
) -> np.ndarray:
    """Compute shortest-path covalent backbone hop distance matrix (inter-chain = inf)."""
    n = len(structure.residues)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    bb = np.asarray(bb_mask, dtype=bool).copy()
    bb = bb | bb.T
    np.fill_diagonal(bb, False)

    chains = np.asarray([r.chain for r in structure.residues], dtype=object)
    bb &= chains[:, None] == chains[None, :]

    if not np.any(bb):
        d_bb = np.full((n, n), np.inf, dtype=np.float64)
        np.fill_diagonal(d_bb, 0.0)
        return d_bb

    d_bb = shortest_path(csr_matrix(bb.astype(np.int8)), directed=False, unweighted=True)
    return np.asarray(d_bb, dtype=np.float64)


def _reconstruct_backbone_nh(
    structure: CleanedStructure,
    bb_mask: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Reconstruct zero-parameter sp2 peptide-plane backbone amide N-H vectors."""
    n = len(structure.residues)
    if n == 0:
        return {}

    order = canonical_residue_order(structure)
    canon_rank = np.empty(n, dtype=np.int64)
    canon_rank[order] = np.arange(n, dtype=np.int64)

    bb_atoms: list[dict[str, np.ndarray]] = []
    for idx in range(n):
        amap: dict[str, np.ndarray] = {}
        for atom_name, _, xyz in structure.heavy_atoms_by_idx[idx]:
            uname = atom_name.strip().upper()
            if uname in ("N", "CA", "C"):
                amap[uname] = np.asarray(xyz, dtype=np.float64)
        bb_atoms.append(amap)

    nh_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(n):
        if normalize_aa3(structure.residues[i].comp) == "PRO":
            continue
        atoms_i = bb_atoms[i]
        if "N" not in atoms_i or "CA" not in atoms_i:
            continue
        nbrs = np.flatnonzero(bb_mask[i])
        prev_candidates = [int(j) for j in nbrs if canon_rank[int(j)] < canon_rank[i]]
        if not prev_candidates:
            continue
        prev_i = max(prev_candidates, key=lambda j: int(canon_rank[j]))
        if "C" not in bb_atoms[prev_i]:
            continue

        r_n = atoms_i["N"]
        r_ca = atoms_i["CA"]
        r_c_prev = bb_atoms[prev_i]["C"]

        v_nc = r_c_prev - r_n
        v_nca = r_ca - r_n
        n_nc = float(np.linalg.norm(v_nc))
        n_nca = float(np.linalg.norm(v_nca))
        if n_nc <= 1e-9 or n_nca <= 1e-9:
            continue

        bisector = (v_nc / n_nc) + (v_nca / n_nca)
        n_bis = float(np.linalg.norm(bisector))
        if n_bis <= 1e-9:
            continue

        d_nh = -bisector / n_bis
        r_h = r_n + PEPTIDE_R_NH * d_nh
        nh_map[i] = (d_nh, r_h)

    return nh_map


def _hb_angular_factor(
    donor_res: int,
    acceptor_xyz: np.ndarray,
    nh_map: dict[int, tuple[np.ndarray, np.ndarray]],
) -> float:
    """Compute DREIDING cos^4(theta_DHA) angular factor with deterministic 1.0 fallback."""
    nh_entry = nh_map.get(donor_res)
    if nh_entry is None:
        return 1.0
    d_nh, r_h = nh_entry
    v_ha = acceptor_xyz - r_h
    n_ha = float(np.linalg.norm(v_ha))
    if n_ha <= 1e-9:
        return 1.0
    cos_align = float(np.dot(d_nh, v_ha / n_ha))
    if cos_align <= 0.0:
        return 0.0
    c2 = cos_align * cos_align
    return c2 * c2


def _assemble_smooth_hinsen_mj96_stiffness(
    structure: CleanedStructure,
    bb_mask: np.ndarray,
    d_bb: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Assemble smooth Hinsen-MJ96 + sp2 backbone H-bond + DREIDING 1-2/1-3 stiffness (R1/R2)."""
    n = len(structure.residues)
    K = np.zeros((n, n), dtype=np.float64)
    nh_map = _reconstruct_backbone_nh(structure, bb_mask)

    # 1. Exact sp2 peptide-plane backbone N-H...O H-bonds (d_bb >= 3)
    bb_coords: list[np.ndarray] = []
    bb_res: list[int] = []
    bb_is_n: list[bool] = []
    bb_is_o: list[bool] = []
    for idx, res in enumerate(structure.residues):
        comp = normalize_aa3(res.comp)
        atoms_sorted = sorted(
            structure.heavy_atoms_by_idx[idx],
            key=lambda item: (item[0].strip().upper(), item[1].strip().upper()),
        )
        for atom_name, _, xyz in atoms_sorted:
            uname = atom_name.strip().upper()
            if uname == "N" and comp != "PRO":
                bb_coords.append(np.asarray(xyz, dtype=np.float64))
                bb_res.append(idx)
                bb_is_n.append(True)
                bb_is_o.append(False)
            elif uname in BACKBONE_ACCEPTOR_ATOMS:
                bb_coords.append(np.asarray(xyz, dtype=np.float64))
                bb_res.append(idx)
                bb_is_n.append(False)
                bb_is_o.append(True)

    hb_edges: set[tuple[int, int]] = set()
    if len(bb_coords) >= 2:
        arr = np.asarray(bb_coords, dtype=np.float64)
        res_arr = np.asarray(bb_res, dtype=np.int64)
        n_arr = np.asarray(bb_is_n, dtype=bool)
        o_arr = np.asarray(bb_is_o, dtype=bool)
        pairs = cKDTree(arr).query_pairs(r=DREIDING_HB_CUTOFF_A, output_type="ndarray")
        hb_prefactor = 120.0 * DREIDING_D_HB / (DREIDING_R_HB * DREIDING_R_HB)
        for p_a, p_b in pairs:
            ia_i, ib_i = int(p_a), int(p_b)
            ra_i, rb_i = int(res_arr[ia_i]), int(res_arr[ib_i])
            if ra_i == rb_i or d_bb[ra_i, rb_i] < 3.0:
                continue
            if n_arr[ia_i] and o_arr[ib_i]:
                f_ang = _hb_angular_factor(ra_i, arr[ib_i], nh_map)
            elif n_arr[ib_i] and o_arr[ia_i]:
                f_ang = _hb_angular_factor(rb_i, arr[ia_i], nh_map)
            else:
                continue
            if f_ang <= 0.0:
                continue
            r_da = float(np.linalg.norm(arr[ia_i] - arr[ib_i]))
            r_eff = max(r_da, DREIDING_R_HB)
            x = DREIDING_R_HB / r_eff
            x10 = x**10
            k_hb = hb_prefactor * (6.0 * x10 - 5.0 * x10 * x * x) * f_ang
            K[ra_i, rb_i] += k_hb
            K[rb_i, ra_i] += k_hb
            hb_edges.add((min(ra_i, rb_i), max(ra_i, rb_i)))

    # 2. Smooth Hinsen-MJ96 C-beta packing (d_bb >= 3, r_cb <= 15.0 A)
    cb_coords = np.asarray(structure.cb_coords, dtype=np.float64)
    aa_idx = np.asarray(
        [AA3_TO_MJ96_IDX.get(normalize_aa3(r.comp), -1) for r in structure.residues],
        dtype=np.int64,
    )
    if n >= 2:
        cb_pairs = cKDTree(cb_coords).query_pairs(r=HINSEN_CUTOFF_A, output_type="ndarray")
        if cb_pairs.size > 0:
            ia = cb_pairs[:, 0]
            ib = cb_pairs[:, 1]
            valid = d_bb[ia, ib] >= 3.0
            ia = ia[valid]
            ib = ib[valid]
            if ia.size > 0:
                r_cb = np.linalg.norm(cb_coords[ia] - cb_coords[ib], axis=1)
                r_eff_nm = np.maximum(r_cb, HINSEN_SWITCH_A) / 10.0
                k_nc = (HINSEN_POWER_COEFF * (r_eff_nm**-6)) * KJ_NM2_TO_KCAL_A2
                known = (aa_idx[ia] >= 0) & (aa_idx[ib] >= 0)
                m_mj = np.ones(ia.size, dtype=np.float64)
                if np.any(known):
                    m_mj[known] = MJ96_MODULATION_MATRIX[aa_idx[ia[known]], aa_idx[ib[known]]]
                k_pair = m_mj * k_nc
                np.add.at(K, (ia, ib), k_pair)
                np.add.at(K, (ib, ia), k_pair)

    # 3. DREIDING covalent peptide backbone
    K[bb_mask] = DREIDING_K_BB

    # 4. Exact intra-chain DREIDING 1-3 bond-angle chord stiffness
    ca = np.asarray(structure.ca_coords, dtype=np.float64)
    for mid in range(n):
        nbrs = np.flatnonzero(bb_mask[mid])
        if nbrs.size < 2:
            continue
        for ia_i in range(nbrs.size):
            u = int(nbrs[ia_i])
            for ib_i in range(ia_i + 1, nbrs.size):
                v = int(nbrs[ib_i])
                if bb_mask[u, v]:
                    continue
                r1 = float(np.linalg.norm(ca[mid] - ca[u]))
                r2 = float(np.linalg.norm(ca[v] - ca[mid]))
                r13 = float(np.linalg.norm(ca[v] - ca[u]))
                if r1 <= 1e-9 or r2 <= 1e-9 or r13 <= 1e-9:
                    continue
                k13 = DREIDING_K_THETA_SERIES3 * (r13 * r13) / (r1 * r1 * r2 * r2)
                K[u, v] += k13
                K[v, u] += k13

    np.fill_diagonal(K, 0.0)
    K = 0.5 * (K + K.T)
    return K, len(hb_edges)


def _assemble_r3_ca_stiffness(structure: CleanedStructure) -> np.ndarray:
    """Assemble strictly C-alpha-only Tier R3 Hinsen (2000) Eq. (25) stiffness matrix."""
    n = len(structure.residues)
    K = np.zeros((n, n), dtype=np.float64)
    if n < 2:
        return K

    ca_coords = np.asarray(structure.ca_coords, dtype=np.float64)
    pairs = cKDTree(ca_coords).query_pairs(r=HINSEN_CUTOFF_A, output_type="ndarray")
    if pairs.size == 0:
        return K

    ia = pairs[:, 0]
    ib = pairs[:, 1]
    r_ca = np.linalg.norm(ca_coords[ia] - ca_coords[ib], axis=1)
    valid = r_ca > 1e-12
    ia = ia[valid]
    ib = ib[valid]
    r_ca = r_ca[valid]
    if ia.size == 0:
        return K

    r_nm = r_ca / 10.0
    k_short = np.maximum(
        (HINSEN_LINEAR_SLOPE * r_nm - HINSEN_LINEAR_INTERCEPT) * KJ_NM2_TO_KCAL_A2,
        HINSEN_CIS_FLOOR_KCAL_A2,
    )
    k_long = (HINSEN_POWER_COEFF * (r_nm**-6)) * KJ_NM2_TO_KCAL_A2
    k_val = np.where(r_ca < HINSEN_SWITCH_A, k_short, k_long)

    K[ia, ib] = k_val
    K[ib, ia] = k_val
    np.fill_diagonal(K, 0.0)
    return K


def build_elastic_stiffness(
    structure: CleanedStructure,
    graph: GraphBundle,
) -> StiffnessSystem3D:
    """Build native 3D vectorial dynamical stiffness system ``H_3D = B_3D @ B_3D.T``.

    On Tiers R1 and R2, assembles smooth Hinsen-MJ96 C-beta packing + sp2 backbone
    H-bonds + DREIDING covalent backbone + exact DREIDING 1-3 bond-angle chord stiffness.
    On Tier R3, assembles strictly C-alpha-only Hinsen (2000) Eq. (25) with zero access
    to heavy atoms, C-beta coordinates, or solvent accessibility.
    """
    n = len(structure.residues)
    tier = structure.resolution_tier

    bb_mask = np.asarray(graph.backbone_mask, dtype=bool).copy()
    if bb_mask.shape == (n, n):
        bb_mask = bb_mask | bb_mask.T
        np.fill_diagonal(bb_mask, False)
        chains = np.asarray([r.chain for r in structure.residues], dtype=object)
        bb_mask &= chains[:, None] == chains[None, :]
    else:
        bb_mask = np.zeros((n, n), dtype=bool)

    d_bb = _compute_backbone_hop_distances(structure, bb_mask)

    if n == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return StiffnessSystem3D(
            n_residues=0,
            n_edges=0,
            resolution_tier=tier,
            heavy_atom_edge_count=0,
            n_components=0,
            edge_u=empty_i,
            edge_v=empty_i,
            edge_k=empty_f,
            B_3D=csc_matrix((0, 0), dtype=np.float64),
            A_inc=csc_matrix((0, 0), dtype=np.float64),
            H_3D=np.zeros((0, 0), dtype=np.float64),
            d_bb=d_bb,
        )

    if tier == ResolutionTier.R3:
        K = _assemble_r3_ca_stiffness(structure)
        heavy_atom_edge_count = 0
    else:
        K, heavy_atom_edge_count = _assemble_smooth_hinsen_mj96_stiffness(structure, bb_mask, d_bb)

    ca_coords = np.asarray(structure.ca_coords, dtype=np.float64)
    keys = [r.key for r in structure.residues]
    iu_raw, ju_raw = np.where(np.triu(K > 0.0, k=1))

    edge_records: list[tuple[str, str, int, int, float]] = []
    for i_idx, j_idx in zip(iu_raw.tolist(), ju_raw.tolist(), strict=True):
        dist = float(np.linalg.norm(ca_coords[j_idx] - ca_coords[i_idx]))
        if dist <= 1e-12:
            continue
        k_ij = float(K[i_idx, j_idx])
        if k_ij <= 0.0 or not np.isfinite(k_ij):
            continue
        if keys[i_idx] < keys[j_idx]:
            edge_records.append((keys[i_idx], keys[j_idx], i_idx, j_idx, k_ij))
        else:
            edge_records.append((keys[j_idx], keys[i_idx], j_idx, i_idx, k_ij))

    edge_records.sort(key=lambda rec: (rec[0], rec[1]))
    n_edges = len(edge_records)

    if n_edges == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return StiffnessSystem3D(
            n_residues=n,
            n_edges=0,
            resolution_tier=tier,
            heavy_atom_edge_count=heavy_atom_edge_count,
            n_components=n,
            edge_u=empty_i,
            edge_v=empty_i,
            edge_k=empty_f,
            B_3D=csc_matrix((3 * n, 0), dtype=np.float64),
            A_inc=csc_matrix((n, 0), dtype=np.float64),
            H_3D=np.zeros((3 * n, 3 * n), dtype=np.float64),
            d_bb=d_bb,
        )

    edge_u = np.asarray([rec[2] for rec in edge_records], dtype=np.int64)
    edge_v = np.asarray([rec[3] for rec in edge_records], dtype=np.int64)
    edge_k = np.asarray([rec[4] for rec in edge_records], dtype=np.float64)

    disp = ca_coords[edge_v] - ca_coords[edge_u]
    unit_u = disp / np.linalg.norm(disp, axis=1, keepdims=True)
    sqrt_k_u = np.sqrt(edge_k)[:, None] * unit_u

    e_arange = np.arange(n_edges, dtype=np.int64)
    b_rows = np.concatenate(
        [
            3 * edge_u,
            3 * edge_u + 1,
            3 * edge_u + 2,
            3 * edge_v,
            3 * edge_v + 1,
            3 * edge_v + 2,
        ]
    )
    b_cols = np.tile(e_arange, 6)
    b_vals = np.concatenate(
        [
            sqrt_k_u[:, 0],
            sqrt_k_u[:, 1],
            sqrt_k_u[:, 2],
            -sqrt_k_u[:, 0],
            -sqrt_k_u[:, 1],
            -sqrt_k_u[:, 2],
        ]
    )
    B_3D = csc_matrix((b_vals, (b_rows, b_cols)), shape=(3 * n, n_edges), dtype=np.float64)

    a_rows = np.concatenate([edge_u, edge_v])
    a_cols = np.concatenate([e_arange, e_arange])
    A_inc = csc_matrix((np.ones(2 * n_edges, dtype=np.float64), (a_rows, a_cols)), shape=(n, n_edges))

    H_3D = (B_3D @ B_3D.T).toarray()
    H_3D = 0.5 * (H_3D + H_3D.T)

    adj_csr = csr_matrix(
        (np.ones(2 * n_edges, dtype=np.int8), (np.concatenate([edge_u, edge_v]), np.concatenate([edge_v, edge_u]))),
        shape=(n, n),
    )
    n_components, _ = connected_components(adj_csr, directed=False)

    return StiffnessSystem3D(
        n_residues=n,
        n_edges=n_edges,
        resolution_tier=tier,
        heavy_atom_edge_count=heavy_atom_edge_count,
        n_components=int(n_components),
        edge_u=edge_u,
        edge_v=edge_v,
        edge_k=edge_k,
        B_3D=B_3D,
        A_inc=A_inc,
        H_3D=H_3D,
        d_bb=d_bb,
    )


__all__ = [
    "StiffnessSystem3D",
    "build_elastic_stiffness",
    "canonical_residue_order",
]
