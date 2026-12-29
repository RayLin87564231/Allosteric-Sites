"""Viscoelastic damped wave, classical diffusive, coherent hinge, and resource operators.

Implements:
  - Exact eigendecomposition of ``H_3D`` with relative zero-mode clamping (``1e-10 * lambda_max``),
  - Zero-parameter macroscopic gyration-radius clocks (ballistic ``kappa_bal`` and classical
    diffusive ``kappa_cl``) matching ``<d^2> == 0.5 * R_g^2``,
  - Deterministic sorted-gap ``1e-9 A`` single-linkage tie-clustered LinMoreau PAVA detrending
    and linear self-return normalization,
  - Solvent-damped viscoelastic harmonic Green's function ``Gw_rSASA`` wave fields and coupled
    residue-residue connectivity matrix ``C^{Gw}`` (with strict C-alpha packing fallback on R3),
  - Range-matched classical overdamped diffusion ``ClDiff`` wave fields (32-node Gauss-Laguerre)
    and coupled connectivity matrix ``C^{ClDiff}`` (8-node Gauss-Laguerre),
  - Coherent static compliance ``ClStat`` wave fields, multiplet-invariant whole-pocket
    sign-crossover ``HingeLog`` susceptibility, and coupled connectivity matrix ``C^{ClStat}``,
  - Pocket distal escape fraction ``E_dist`` and seeded coupled connectivity readout ``C_bar_pos``,
  - Elementary ``{rz, sx, x, cx}`` sparse bipartite ``H_osc^3D`` FTQC resource accounting
    (Babbush et al. 2023; Liu et al. 2024; Maslov 2016).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.laguerre import laggauss
from scipy.linalg import eigh
from scipy.linalg import solve as dense_solve
from scipy.optimize import brentq
from scipy.sparse import csc_matrix

from evalpipe.hygiene import CleanedStructure
from evalpipe.models import ResolutionTier

if not __package__:
    _submissions_root = str(Path(__file__).resolve().parent.parent)
    if _submissions_root not in sys.path:
        sys.path.insert(0, _submissions_root)
    from coherent_damped_allostery.constants import (
        DEGENERATE_MODE_REL_TOL,
        DISTAL_EUCLIDEAN_CUTOFF_A,
        ELEMENTARY_GATE_BASIS,
        HINSEN_CUTOFF_A,
        PAVA_TIE_TOL_A,
        ZERO_MODE_REL_TOL,
    )
    from coherent_damped_allostery.elastic_network import StiffnessSystem3D
    from coherent_damped_allostery.pocket_entities import PocketEntity
else:
    from .constants import (
        DEGENERATE_MODE_REL_TOL,
        DISTAL_EUCLIDEAN_CUTOFF_A,
        ELEMENTARY_GATE_BASIS,
        HINSEN_CUTOFF_A,
        PAVA_TIE_TOL_A,
        ZERO_MODE_REL_TOL,
    )
    from .elastic_network import StiffnessSystem3D
    from .pocket_entities import PocketEntity

_LAG_U32, _LAG_W32 = laggauss(32)
_LAG_U8, _LAG_W8 = laggauss(8)


@dataclass(frozen=True)
class SpectralDecomp3D:
    """Eigendecomposition of the 3N x 3N dynamical stiffness matrix ``H_3D``."""

    evals: np.ndarray
    omega: np.ndarray
    evecs: np.ndarray
    n_zero: int
    gamma0: float
    omega_max: float


@dataclass(frozen=True)
class MacroscopicClocks:
    """Zero-parameter macroscopic gyration-radius relaxation clocks."""

    kappa_bal: float
    kappa_cl: float
    rho_bal: float


def decompose_h3d(H3: np.ndarray) -> SpectralDecomp3D:
    """Symmetrize and eigendecompose ``H_3D`` with relative zero-mode clamping."""
    H_arr = np.asarray(H3, dtype=np.float64)
    dim = int(H_arr.shape[0])
    if dim == 0:
        empty = np.zeros(0, dtype=np.float64)
        return SpectralDecomp3D(
            evals=empty,
            omega=empty,
            evecs=np.zeros((0, 0), dtype=np.float64),
            n_zero=0,
            gamma0=1.0,
            omega_max=0.0,
        )

    H_sym = 0.5 * (H_arr + H_arr.T)
    evals, evecs = eigh(H_sym)
    lam_max = float(evals[-1]) if evals.size > 0 else 0.0
    if not math.isfinite(lam_max) or lam_max <= 0.0:
        zeros = np.zeros(dim, dtype=np.float64)
        return SpectralDecomp3D(
            evals=zeros,
            omega=zeros,
            evecs=evecs,
            n_zero=dim,
            gamma0=1.0,
            omega_max=0.0,
        )

    tol = ZERO_MODE_REL_TOL * lam_max
    evals_clamped = np.where(evals <= tol, 0.0, evals)
    omega = np.sqrt(evals_clamped)
    n_zero = int(np.sum(evals_clamped == 0.0))
    gamma0 = float(np.median(omega[n_zero:])) if n_zero < dim else 1.0
    if not math.isfinite(gamma0) or gamma0 <= 0.0:
        gamma0 = 1.0
    omega_max = float(omega[-1])
    return SpectralDecomp3D(
        evals=evals_clamped,
        omega=omega,
        evecs=evecs,
        n_zero=n_zero,
        gamma0=gamma0,
        omega_max=omega_max,
    )


def _solve_monotone_spectral_d2(
    lam: np.ndarray,
    c_weights: np.ndarray,
    n_residues: int,
    target_d2: float,
    fallback_eta: float,
) -> float:
    """Solve ``(2/N) * sum((lam / (2*eta + lam)) * c_weights) == target_d2`` via Brent's method."""
    pos_mask = (lam > 0.0) & (c_weights > 0.0)
    if n_residues <= 1 or not np.any(pos_mask) or target_d2 <= 0.0:
        return max(float(fallback_eta), 1e-6)

    lam_p = lam[pos_mask]
    c_p = c_weights[pos_mask]
    d2_max = (2.0 / float(n_residues)) * float(np.sum(c_p))
    if d2_max <= 1e-15:
        return max(float(fallback_eta), 1e-6)

    eff_target = target_d2 if target_d2 < (1.0 - 1e-9) * d2_max else 0.5 * d2_max

    def residual(eta: float) -> float:
        two_eta = 2.0 * eta
        d2_val = (2.0 / float(n_residues)) * float(np.sum((lam_p / (two_eta + lam_p)) * c_p))
        return d2_val - eff_target

    lam_scale = float(np.max(lam_p))
    lo = max(1e-12 * lam_scale, 1e-15)
    hi = max(lam_scale, 1.0)
    for _ in range(40):
        if residual(lo) > 0.0:
            break
        lo *= 0.1
    for _ in range(40):
        if residual(hi) < 0.0:
            break
        hi *= 10.0

    if residual(lo) <= 0.0 or residual(hi) >= 0.0:
        return max(float(fallback_eta), 1e-6)

    eta_root = float(brentq(residual, lo, hi, xtol=1e-12, rtol=1e-12))
    return max(eta_root, 1e-15)


def _solve_eta_g_ballistic(
    omega: np.ndarray,
    evecs: np.ndarray,
    coords: np.ndarray,
    fallback_eta: float,
) -> float:
    """Solve ``<d^2>_{K^(u)(2*eta_u)} == 0.5 * R_g^2`` via exact 1D spectral Cauchy bisection."""
    n = int(coords.shape[0])
    dim = int(omega.size)
    if n <= 1 or dim == 0:
        return max(float(fallback_eta), 1e-6)

    R_c = np.asarray(coords, dtype=np.float64) - np.mean(coords, axis=0, keepdims=True)
    rg2 = float(np.mean(np.sum(R_c * R_c, axis=1)))
    if rg2 <= 0.0:
        return max(float(fallback_eta), 1e-6)

    dw2 = (omega[:, None] - omega[None, :]) ** 2
    U = np.asarray(evecs, dtype=np.float64)
    W_sq = np.zeros((dim, dim), dtype=np.float64)
    for axis_idx in range(3):
        r_rep = np.repeat(R_c[:, axis_idx], 3)
        Wb = U.T @ (r_rep[:, None] * U)
        W_sq += Wb * Wb

    pos = (dw2 > 0.0) & (W_sq > 0.0)
    if not np.any(pos):
        return max(float(fallback_eta), 1e-6)

    dw2_p = dw2[pos]
    w_p = W_sq[pos]
    d2_max = (2.0 / float(dim)) * float(np.sum(w_p))
    if d2_max <= 1e-15:
        return max(float(fallback_eta), 1e-6)

    target_d2 = 0.5 * rg2
    eff_target = target_d2 if target_d2 < (1.0 - 1e-9) * d2_max else 0.5 * d2_max

    def residual(eta: float) -> float:
        te2 = (2.0 * eta) ** 2
        d2_val = (2.0 / float(dim)) * float(np.sum((dw2_p / (te2 + dw2_p)) * w_p))
        return d2_val - eff_target

    w_scale = max(float(omega[-1]), 1.0)
    lo = max(1e-12 * w_scale, 1e-15)
    hi = w_scale
    for _ in range(40):
        if residual(lo) > 0.0:
            break
        lo *= 0.1
    for _ in range(40):
        if residual(hi) < 0.0:
            break
        hi *= 10.0

    if residual(lo) <= 0.0 or residual(hi) >= 0.0:
        return max(float(fallback_eta), 1e-6)

    eta_root = float(brentq(residual, lo, hi, xtol=1e-12, rtol=1e-12))
    return max(eta_root, 1e-15)


def solve_macroscopic_clocks(decomp: SpectralDecomp3D, ca_coords: np.ndarray) -> MacroscopicClocks:
    """Solve zero-parameter ballistic ``kappa_bal`` and classical diffusive ``kappa_cl`` clocks."""
    coords = np.asarray(ca_coords, dtype=np.float64)
    n = int(coords.shape[0])
    if n <= 1 or decomp.n_zero >= int(decomp.evals.size):
        k_fb = max(float(decomp.gamma0), 1e-6)
        return MacroscopicClocks(kappa_bal=k_fb, kappa_cl=k_fb * k_fb, rho_bal=1.0)

    eta_u = _solve_eta_g_ballistic(decomp.omega, decomp.evecs, coords, 0.5 * decomp.gamma0)
    kappa_bal = 2.0 * eta_u

    R_c = coords - np.mean(coords, axis=0, keepdims=True)
    rg2 = float(np.mean(np.sum(R_c * R_c, axis=1)))
    U_res = decomp.evecs.reshape(n, 3, 3 * n)
    M_proj = np.tensordot(R_c, U_res, axes=([0], [0]))
    c_w = (1.0 / 3.0) * np.sum(M_proj * M_proj, axis=(0, 1))
    eta_cl = _solve_monotone_spectral_d2(decomp.evals, c_w, n, 0.5 * rg2, max(0.5 * decomp.gamma0**2, 1e-6))
    kappa_cl = 2.0 * eta_cl

    w_nz = decomp.omega[decomp.n_zero :]
    w7 = float(w_nz[0]) if w_nz.size > 0 else 1.0
    rho_bal = kappa_bal / max(w7, 1e-12)
    return MacroscopicClocks(kappa_bal=kappa_bal, kappa_cl=kappa_cl, rho_bal=rho_bal)


def group_degenerate_modes(
    omega: np.ndarray,
    *,
    rel_tol: float = DEGENERATE_MODE_REL_TOL,
) -> list[tuple[int, int]]:
    """Partition sorted non-zero frequencies into contiguous degenerate slices ``(start, end)``."""
    w = np.asarray(omega, dtype=np.float64).reshape(-1)
    m = int(w.size)
    if m == 0:
        return []
    w_max = float(w[-1])
    if w_max <= 0.0:
        return [(0, m)]
    gap_tol = float(rel_tol) * w_max
    splits = np.flatnonzero(np.diff(w) > gap_tol) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [m]))
    return [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist(), strict=True)]


def _pava_nonincreasing_weighted(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact weighted non-increasing Pool Adjacent Violators Algorithm (PAVA)."""
    m = int(values.size)
    if m <= 1 or bool(np.all(np.diff(values) <= 0.0)):
        return values.copy()

    b_vals: list[float] = []
    b_wts: list[float] = []
    b_lens: list[int] = []
    for val, wt in zip(values.tolist(), weights.tolist(), strict=True):
        v = float(val)
        cur_w = float(wt)
        cur_len = 1
        while b_vals and b_vals[-1] < v:
            pv = b_vals.pop()
            pw = b_wts.pop()
            pl = b_lens.pop()
            nw = pw + cur_w
            v = pv if pv == v else (pv + (v - pv) * (cur_w / nw))
            cur_w = nw
            cur_len += pl
        b_vals.append(v)
        b_wts.append(cur_w)
        b_lens.append(cur_len)

    fit = np.empty(m, dtype=np.float64)
    pos = 0
    for v, length in zip(b_vals, b_lens, strict=True):
        fit[pos : pos + length] = v
        pos += length
    return fit


def lin_moreau_detrend(
    M: np.ndarray,
    ca_dmat: np.ndarray,
    *,
    tie_tol_A: float = PAVA_TIE_TOL_A,
) -> np.ndarray:
    """Pure LinMoreau convex-cone distance detrending with 1e-9 A single-linkage tie clustering."""
    M_arr = np.asarray(M, dtype=np.float64)
    n = int(M_arr.shape[0])
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)

    M_sym = 0.5 * (M_arr + M_arr.T)
    dmat = np.asarray(ca_dmat, dtype=np.float64)
    iu, ju = np.triu_indices(n, k=1)
    d = dmat[iu, ju]
    v = M_sym[iu, ju]

    order = np.argsort(d, kind="mergesort")
    d_s = d[order]
    v_s = v[order]

    gaps = np.diff(d_s) > float(tie_tol_A)
    starts = np.concatenate(([0], np.flatnonzero(gaps) + 1))
    ends = np.concatenate((starts[1:], [d_s.size]))
    counts = (ends - starts).astype(np.float64)

    n_clusters = int(starts.size)
    cluster_means = np.empty(n_clusters, dtype=np.float64)
    for c_idx in range(n_clusters):
        s_i = int(starts[c_idx])
        e_i = int(ends[c_idx])
        if e_i - s_i == 1:
            cluster_means[c_idx] = float(v_s[s_i])
        else:
            seg = v_s[s_i:e_i]
            first = float(seg[0])
            if bool(np.all(seg == first)):
                cluster_means[c_idx] = first
            else:
                cluster_means[c_idx] = math.fsum(seg.tolist()) / float(e_i - s_i)

    fit_clusters = _pava_nonincreasing_weighted(cluster_means, counts)
    fit_sorted = np.repeat(fit_clusters, ends - starts)

    fit_upper = np.empty_like(v)
    fit_upper[order] = fit_sorted
    res_upper = v - fit_upper

    C = np.zeros((n, n), dtype=np.float64)
    C[iu, ju] = res_upper
    C[ju, iu] = res_upper
    np.fill_diagonal(C, 0.0)
    return C


def normalize_self_return_linear(M: np.ndarray) -> np.ndarray:
    """Compute linear self-return normalized coupling ``M_ij / sqrt(M_ii M_jj)`` with zero diagonal."""
    M_arr = np.asarray(M, dtype=np.float64)
    n = int(M_arr.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    M_sym = np.maximum(0.5 * (M_arr + M_arr.T), 0.0)
    diag = np.diag(M_sym)
    tol = ZERO_MODE_REL_TOL * max(1.0, float(np.max(np.abs(diag))))
    inv_sqrt = np.where(diag > tol, 1.0 / np.sqrt(np.maximum(diag, tol)), 0.0)
    M_corr = M_sym * (inv_sqrt[:, None] * inv_sqrt[None, :])
    M_corr = 0.5 * (M_corr + M_corr.T)
    np.fill_diagonal(M_corr, 0.0)
    return M_corr


def compute_solvent_damping(structure: CleanedStructure, gamma0: float) -> np.ndarray:
    """Compute per-residue hydrodynamic solvent damping ``gamma_i`` (R3 uses strictly C-alpha packing)."""
    g0 = max(float(gamma0), 1e-12)
    if structure.resolution_tier == ResolutionTier.R3:
        nbr = np.asarray(structure.ca_neighbors_10a_array, dtype=np.float64)
        phi = 1.0 - nbr / max(float(np.max(nbr)) if nbr.size > 0 else 1.0, 1.0)
        return g0 * (1.0 + phi)
    rsasa = np.clip(np.asarray(structure.rsasa_array, dtype=np.float64), 0.0, 2.0)
    return g0 * (1.0 + rsasa)


def compute_pocket_distal_escape(
    W: np.ndarray,
    pockets: Sequence[PocketEntity],
    ca_dmat: np.ndarray,
) -> np.ndarray:
    """Compute per-pocket distal wave-energy escape fraction ``E_dist(X_c) in [0, 1]``."""
    m = len(pockets)
    if m == 0:
        return np.zeros(0, dtype=np.float64)

    dmat = np.asarray(ca_dmat, dtype=np.float64)
    n = int(dmat.shape[0])
    d_pock_res = np.zeros((m, n), dtype=np.float64)
    for pi, pk in enumerate(pockets):
        d_pock_res[pi] = np.min(dmat[list(pk.lining), :], axis=0)

    dmask = d_pock_res > DISTAL_EUCLIDEAN_CUTOFF_A
    emp = ~np.any(dmask, axis=1)
    if np.any(emp):
        dmask[emp, :] = True

    W_arr = np.asarray(W, dtype=np.float64)
    tot = np.sum(W_arr, axis=1)
    ds = np.sum(np.where(dmask, W_arr, 0.0), axis=1)
    return np.where(tot > 1e-30, np.clip(ds / np.where(tot > 1e-30, tot, 1.0), 0.0, 1.0), 0.0)


def compute_gw_rsasa_response(
    pockets: Sequence[PocketEntity],
    structure: CleanedStructure,
    system: StiffnessSystem3D,
    decomp: SpectralDecomp3D,
    kappa_bal: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute solvent-damped viscoelastic harmonic response ``W_gw`` and coupled ``C^{Gw}``.

    Solves ``(H_3D - kappa_bal^2 I - i * kappa_bal * diag(gamma_3n)) X = [B_dip, I_{3N}]``
    in a single complex symmetric factorization, yielding exact pocket-dipole wave fields
    ``W_gw (M x N)`` and coupled residue-residue connectivity matrix ``C^{Gw} (N x N)``.
    """
    n = system.n_residues
    m = len(pockets)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    dim = 3 * n
    gamma_res = compute_solvent_damping(structure, decomp.gamma0)
    gamma_3n = np.repeat(gamma_res, 3)

    A_gw = system.H_3D.astype(np.complex128)
    idx3 = np.arange(dim, dtype=np.int64)
    A_gw[idx3, idx3] -= (kappa_bal * kappa_bal) + 1j * (kappa_bal * gamma_3n)

    eye_3n = np.eye(dim, dtype=np.complex128)
    if m > 0:
        B_dip = np.column_stack([pk.b_unit for pk in pockets]).astype(np.complex128)
        rhs = np.hstack([B_dip, eye_3n])
        sol = dense_solve(A_gw, rhs, assume_a="sym", overwrite_a=True, overwrite_b=True)
        X_gw = sol[:, :m]
        G_gw = sol[:, m:]
        W_gw = np.sum(np.abs(X_gw.reshape(n, 3, m)) ** 2, axis=1).T
    else:
        G_gw = dense_solve(A_gw, eye_3n, assume_a="sym", overwrite_a=True, overwrite_b=True)
        W_gw = np.zeros((0, n), dtype=np.float64)

    K_gw = (np.real(G_gw) ** 2 + np.imag(G_gw) ** 2).reshape(n, 3, n, 3).sum(axis=(1, 3))
    C_gw = lin_moreau_detrend(normalize_self_return_linear(K_gw), structure.ca_dmat)
    return W_gw, C_gw


def compute_cldiff_response(
    pockets: Sequence[PocketEntity],
    decomp: SpectralDecomp3D,
    kappa_cl: float,
    ca_dmat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute range-matched classical overdamped diffusion ``W_diff`` and coupled ``C^{ClDiff}``.

    Uses exact 32-node Gauss-Laguerre quadrature for pocket wave fields ``W_diff`` and
    8-node Gauss-Laguerre quadrature for the coupled residue-residue kernel ``C^{ClDiff}``.
    """
    dim = int(decomp.evals.size)
    n = dim // 3
    m = len(pockets)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    ev_nz = decomp.evals[decomp.n_zero :]
    U_nz = decomp.evecs[:, decomp.n_zero :]
    if ev_nz.size == 0:
        return np.zeros((m, n), dtype=np.float64), np.zeros((n, n), dtype=np.float64)

    k_eff = max(float(kappa_cl), 1e-12)
    W_diff = np.zeros((m, n), dtype=np.float64)
    if m > 0:
        B_dip = np.column_stack([pk.b_unit for pk in pockets])
        P_mode = U_nz.T @ B_dip
        for u_q, wt_q in zip(_LAG_U32.tolist(), _LAG_W32.tolist(), strict=True):
            t_q = u_q / k_eff
            filt = (-np.expm1(-ev_nz * t_q)) / ev_nz
            X_q = U_nz @ (P_mode * filt[:, None])
            W_diff += wt_q * np.sum(X_q.reshape(n, 3, m) ** 2, axis=1).T

    K_cd = np.zeros((n, n), dtype=np.float64)
    for u_q, wt_q in zip(_LAG_U8.tolist(), _LAG_W8.tolist(), strict=True):
        t_q = u_q / k_eff
        filt = (-np.expm1(-ev_nz * t_q)) / ev_nz
        G_t = (U_nz * filt[None, :]) @ U_nz.T
        K_cd += wt_q * (G_t * G_t).reshape(n, 3, n, 3).sum(axis=(1, 3))

    C_cldiff = lin_moreau_detrend(normalize_self_return_linear(K_cd), ca_dmat)
    return W_diff, C_cldiff


def compute_clstat_hinge_response(
    pockets: Sequence[PocketEntity],
    structure: CleanedStructure,
    system: StiffnessSystem3D,
    decomp: SpectralDecomp3D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute coherent static wave field ``W_stat``, multiplet-invariant ``HingeLog``, and ``C^{ClStat}``."""
    n = system.n_residues
    m = len(pockets)
    if n == 0:
        return (
            np.zeros((0, 0), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
        )

    ev_nz = decomp.evals[decomp.n_zero :]
    w_nz = decomp.omega[decomp.n_zero :]
    U_nz = decomp.evecs[:, decomp.n_zero :]
    if ev_nz.size == 0:
        return (
            np.zeros((m, n), dtype=np.float64),
            np.zeros(m, dtype=np.float64),
            np.zeros((n, n), dtype=np.float64),
        )

    # 1. Coherent static compliance wave field & coupled CMat
    if m > 0:
        B_dip = np.column_stack([pk.b_unit for pk in pockets])
        P_mode = U_nz.T @ B_dip
        X_stat = U_nz @ (P_mode / ev_nz[:, None])
        W_stat = np.sum(X_stat.reshape(n, 3, m) ** 2, axis=1).T
    else:
        W_stat = np.zeros((0, n), dtype=np.float64)

    C_pinv = (U_nz / ev_nz[None, :]) @ U_nz.T
    Cb = C_pinv.reshape(n, 3, n, 3)
    G2 = np.einsum("iajb,iajb->ij", Cb, Cb, optimize=True)
    C_clstat = lin_moreau_detrend(normalize_self_return_linear(G2), structure.ca_dmat)

    # 2. Multiplet-invariant whole-pocket sign-crossover susceptibility B_hinge^log
    b_hinge = np.zeros(m, dtype=np.float64)
    if m == 0 or system.n_edges == 0:
        return W_stat, b_hinge, C_clstat

    nc_mask = system.d_bb[system.edge_u, system.edge_v] >= 3.0
    k_bar_nc = float(np.median(system.edge_k[nc_mask])) if np.any(nc_mask) else float(np.median(system.edge_k))
    sqrt_kbar = math.sqrt(max(k_bar_nc, 1e-12))

    groups = group_degenerate_modes(w_nz, rel_tol=DEGENERATE_MODE_REL_TOL)
    n_g = len(groups)
    g_w = np.asarray([float(np.mean(w_nz[s:e])) for s, e in groups], dtype=np.float64)
    g_lam = g_w * g_w
    g_d = np.asarray([e - s for s, e in groups], dtype=np.float64)
    z_th = float(np.sum(g_d / g_lam))
    w_th = (1.0 / g_lam) / max(z_th, 1e-30)

    cum_th = np.cumsum(g_d * w_th)
    n_g_eff = int(np.searchsorted(cum_th, 0.99)) + 1
    n_g_eff = min(n_g, max(n_g_eff, min(n_g, 64)))
    while n_g_eff > 1 and groups[n_g_eff - 1][1] > 512:
        n_g_eff -= 1
    eff_groups = groups[:n_g_eff]
    eff_end_col = eff_groups[-1][1]
    U_eff = U_nz[:, :eff_end_col]
    U_eff_res = U_eff.reshape(n, 3, eff_end_col)

    ca = np.asarray(structure.ca_coords, dtype=np.float64)
    dmat = np.asarray(structure.ca_dmat, dtype=np.float64)
    d_bb = np.asarray(system.d_bb, dtype=np.float64)

    for p_i, pk in enumerate(pockets):
        lin = pk.lining
        eu_p: list[int] = []
        ev_p: list[int] = []
        for idx_a in range(len(lin)):
            ri = lin[idx_a]
            for idx_b in range(idx_a + 1, len(lin)):
                rj = lin[idx_b]
                if d_bb[ri, rj] >= 3.0 and 1e-9 < dmat[ri, rj] <= HINSEN_CUTOFF_A:
                    eu_p.append(ri)
                    ev_p.append(rj)
        n_ep = len(eu_p)
        if n_ep == 0:
            continue
        eu_a = np.asarray(eu_p, dtype=np.int64)
        ev_a = np.asarray(ev_p, dtype=np.int64)
        disp = ca[ev_a] - ca[eu_a]
        u_hat = disp / np.linalg.norm(disp, axis=1, keepdims=True)
        sku = sqrt_kbar * u_hat
        ea_p = np.arange(n_ep, dtype=np.int64)
        bp_rows = np.concatenate([3 * eu_a, 3 * eu_a + 1, 3 * eu_a + 2, 3 * ev_a, 3 * ev_a + 1, 3 * ev_a + 2])
        bp_cols = np.tile(ea_p, 6)
        bp_vals = np.concatenate([sku[:, 0], sku[:, 1], sku[:, 2], -sku[:, 0], -sku[:, 1], -sku[:, 2]])
        B_p_sp = csc_matrix((bp_vals, (bp_rows, bp_cols)), shape=(3 * n, n_ep), dtype=np.float64)
        proj = np.asarray((B_p_sp.T @ U_eff).T, dtype=np.float64)
        proj_sq = proj * proj
        dot_ij = np.sum(U_eff_res[eu_a] * U_eff_res[ev_a], axis=1)
        h_sum = 0.0
        for gi, (s, e) in enumerate(eff_groups):
            tr_g = np.sum(dot_ij[:, s:e], axis=1)
            hinge_m = tr_g < 0.0
            if np.any(hinge_m):
                sig_g = float(np.sum(proj_sq[s:e, hinge_m])) / float(g_lam[gi])
                h_sum += float(g_d[gi] * w_th[gi]) * math.log1p(sig_g / float(n_ep))
        b_hinge[p_i] = 0.5 * h_sum

    return W_stat, b_hinge, C_clstat


def compute_seeded_cbar_pocket_scores(
    pockets: Sequence[PocketEntity],
    cmat_gw: np.ndarray,
    ortho_indices: Sequence[int],
) -> np.ndarray:
    """Compute seeded pocket coupling ``mean_{i in L(X_c), o in O} max(0, C^{Gw}[i, o])``."""
    m = len(pockets)
    if m == 0:
        return np.zeros(0, dtype=np.float64)

    C_pos = np.maximum(np.asarray(cmat_gw, dtype=np.float64), 0.0)
    n = int(C_pos.shape[0])
    if n == 0:
        return np.zeros(m, dtype=np.float64)

    valid_ortho = sorted({int(i) for i in ortho_indices if 0 <= int(i) < n})
    if not valid_ortho:
        valid_ortho = list(range(n))

    out = np.empty(m, dtype=np.float64)
    for pi, pk in enumerate(pockets):
        out[pi] = float(np.mean(C_pos[np.ix_(list(pk.lining), valid_ortho)]))
    return out


def estimate_oscillator3d_resources(
    n_residues: int,
    n_edges: int,
    trotter_steps: int = 10,
) -> dict[str, Any]:
    """Compute elementary ``{rz, sx, x, cx}`` resource counts for sparse bipartite ``H_osc^3D``.

    Follows Babbush et al. (2023, PRX 13:041041) sparse bipartite coupled-oscillator
    block-encoding (``q_pos = ceil(log2(3N))``, ``n_qubits = 2 * q_pos + r + 4`` with ``r = 4``
    precision ancillas) plus Liu et al. (2024) sparse QROM edge loading (``2 * |E| * q_pos``)
    and Maslov (2016) linear-ancilla multi-controlled rotation synthesis. Strictly satisfies
    ``data_loading_2q_gates + evolution_2q_gates == n_2q_gates`` and the Pigeonhole depth
    bounds ``ceil(n_2q_gates / floor(n_qubits / 2)) <= depth_2q <= n_2q_gates``.
    """
    n = max(1, int(n_residues))
    e = max(0, int(n_edges))
    steps = max(1, int(trotter_steps))

    q_pos = max(1, math.ceil(math.log2(max(3 * n, 2))))
    precision_ancillas = 4
    n_qubits = 2 * q_pos + precision_ancillas + 4

    n_set_bits = int(3 * n).bit_count()
    prep_2q = 0 if n_set_bits <= 1 else min(3 * q_pos, 2 * (n_set_bits - 1) + q_pos)
    prep_1q = 3 * q_pos + 6 * prep_2q

    qrom_2q = 2 * e * q_pos
    qrom_1q = 4 * e * q_pos
    data_loading_2q = prep_2q + qrom_2q

    ctrl = max(1, q_pos - 1)
    mcx_per_edge = 2 if ctrl == 1 else (8 * ctrl - 6)
    evol_2q_per_edge = 2 * q_pos + mcx_per_edge
    evol_1q_per_edge = 4 * q_pos + 12 * ctrl
    evolution_2q = steps * e * evol_2q_per_edge
    evolution_1q = steps * e * evol_1q_per_edge

    total_2q = data_loading_2q + evolution_2q
    total_1q = prep_1q + qrom_1q + evolution_1q

    if total_2q == 0:
        depth_2q = 0
    else:
        pigeonhole_lb = math.ceil(total_2q / max(1, n_qubits // 2))
        serial_est = prep_2q + (qrom_2q // max(1, q_pos // 2)) + evolution_2q
        depth_2q = min(total_2q, max(pigeonhole_lb, serial_est))

    return {
        "n_residues": n,
        "subspace_dim": 3 * n + e,
        "hilbert_dim": 1 << n_qubits,
        "n_qubits": int(n_qubits),
        "n_edges": e,
        "trotter_steps": steps,
        "state_prep_1q_gates": int(prep_1q),
        "state_prep_2q_gates": int(prep_2q),
        "data_loading_2q_gates": int(data_loading_2q),
        "evolution_2q_gates": int(evolution_2q),
        "n_1q_gates": int(total_1q),
        "n_2q_gates": int(total_2q),
        "depth_2q": int(depth_2q),
        "gate_basis": list(ELEMENTARY_GATE_BASIS),
        "opaque_multi_qubit_unitary": False,
        "compilation_method": "babbush2023_sparse_bipartite_oscillator3d_plus_prefix_qrom",
    }


__all__ = [
    "MacroscopicClocks",
    "SpectralDecomp3D",
    "compute_cldiff_response",
    "compute_clstat_hinge_response",
    "compute_gw_rsasa_response",
    "compute_pocket_distal_escape",
    "compute_seeded_cbar_pocket_scores",
    "compute_solvent_damping",
    "decompose_h3d",
    "estimate_oscillator3d_resources",
    "group_degenerate_modes",
    "lin_moreau_detrend",
    "normalize_self_return_linear",
    "solve_macroscopic_clocks",
]
