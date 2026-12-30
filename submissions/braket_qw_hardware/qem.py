"""Quantum Error Mitigation (QEM) and CVaR readout post-processing."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

if not __package__:
    _sub_root = str(Path(__file__).resolve().parent.parent)
    if _sub_root not in sys.path:
        sys.path.insert(0, _sub_root)
    from braket_qw_hardware.compiler import GateOp
    from braket_qw_hardware.ir import SpinHamiltonianIR, evaluate_bitstring_energy
else:
    from .compiler import GateOp
    from .ir import SpinHamiltonianIR, evaluate_bitstring_energy


def build_readout_calibration_ops(n_qubits: int) -> tuple[list[GateOp], list[GateOp]]:
    """Return the two lightweight calibration circuits (|0...0> and |1...1>)."""
    ops_zero: list[GateOp] = []
    ops_one = [GateOp("rx", (q,), float(np.pi)) for q in range(n_qubits)]
    return ops_zero, ops_one


def fit_tensor_readout_calibration(
    counts_zero: Mapping[str, int],
    counts_one: Mapping[str, int],
    n_qubits: int,
) -> list[np.ndarray]:
    """Estimate per-qubit 2x2 readout confusion matrix M_q[meas, prep]."""
    tot0 = max(sum(counts_zero.values()), 1)
    tot1 = max(sum(counts_one.values()), 1)
    mats: list[np.ndarray] = []
    for q in range(n_qubits):
        p00 = sum(c for bs, c in counts_zero.items() if bs[q] == "0") / tot0
        p10 = 1.0 - p00
        p11 = sum(c for bs, c in counts_one.items() if bs[q] == "1") / tot1
        p01 = 1.0 - p11
        m_q = np.array([[p00, p01], [p10, p11]], dtype=np.float64)
        if abs(float(np.linalg.det(m_q))) < 1e-6:
            m_q = np.eye(2, dtype=np.float64)
        mats.append(m_q)
    return mats


def counts_to_probs(counts: Mapping[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    if total <= 0:
        return {}
    return {bs: float(c) / float(total) for bs, c in counts.items() if c > 0}


def apply_marginal_readout_mitigation(
    probs: Mapping[str, float],
    cal_mats: list[np.ndarray],
) -> tuple[list[float], dict[str, float]]:
    """Compute readout-mitigated <Z_q> expectations and reweighted bitstring probs."""
    n = len(cal_mats)
    if not probs:
        return [0.0] * n, {}

    raw_p0 = np.zeros(n, dtype=np.float64)
    for bs, p in probs.items():
        for q, ch in enumerate(bs):
            if ch == "0":
                raw_p0[q] += p

    mit_p0 = np.zeros(n, dtype=np.float64)
    mean_z: list[float] = []
    for q in range(n):
        v_raw = np.array([raw_p0[q], 1.0 - raw_p0[q]], dtype=np.float64)
        v_mit = np.linalg.solve(cal_mats[q], v_raw)
        v_mit = np.clip(v_mit, 0.0, 1.0)
        s = float(v_mit.sum())
        if s > 1e-12:
            v_mit /= s
        else:
            v_mit = np.array([0.5, 0.5], dtype=np.float64)
        mit_p0[q] = float(v_mit[0])
        mean_z.append(float(v_mit[0] - v_mit[1]))

    mit_probs: dict[str, float] = {}
    for bs, p in probs.items():
        w = 1.0
        for q, ch in enumerate(bs):
            if ch == "0":
                w *= float(np.clip(mit_p0[q] / max(raw_p0[q], 1e-4), 0.5, 2.0))
            else:
                w *= float(np.clip((1.0 - mit_p0[q]) / max(1.0 - raw_p0[q], 1e-4), 0.5, 2.0))
        mit_probs[bs] = float(p) * w

    norm = sum(mit_probs.values())
    if norm > 1e-15:
        mit_probs = {bs: p / norm for bs, p in mit_probs.items()}
    return mean_z, mit_probs


def compute_mean_z(probs: Mapping[str, float], n_qubits: int) -> list[float]:
    """Compute exact single-qubit <Z_q> from a bitstring probability dictionary."""
    z_acc = np.zeros(n_qubits, dtype=np.float64)
    for bs, p in probs.items():
        for q, ch in enumerate(bs):
            z_acc[q] += p if ch == "0" else -p
    return [float(x) for x in z_acc]


def select_cvar_bitstrings(
    probs: Mapping[str, float],
    ir: SpinHamiltonianIR,
    *,
    alpha: float = 0.10,
    top_k: int = 16,
    min_hamming: int = 2,
) -> tuple[float, list[str]]:
    """Evaluate exact E(s) on measured bitstrings, compute CVaR_alpha, and pick diverse Top-K."""
    if not probs:
        return 0.0, []
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")

    scored = sorted(
        ((evaluate_bitstring_energy(ir, bs), bs, float(p)) for bs, p in probs.items() if p > 0.0),
        key=lambda item: (item[0], item[1]),
    )

    mass = 0.0
    cvar_num = 0.0
    for e_val, _, p in scored:
        take = min(p, alpha - mass)
        if take <= 0.0:
            break
        cvar_num += take * e_val
        mass += take
        if mass >= alpha - 1e-12:
            break
    cvar_energy = cvar_num / max(mass, 1e-15)

    picked: list[str] = []
    for _, bs, _ in scored:
        if all(sum(a != b for a, b in zip(bs, prev)) >= min_hamming for prev in picked):
            picked.append(bs)
            if len(picked) >= top_k:
                break
    if len(picked) < top_k:
        for _, bs, _ in scored:
            if bs not in picked:
                picked.append(bs)
                if len(picked) >= top_k:
                    break
    return float(cvar_energy), picked


def extrapolate_zne_linear(val_s1: float, val_s3: float) -> float:
    """2-point Richardson / linear Zero-Noise Extrapolation from scale factors (1, 3)."""
    return float(1.5 * val_s1 - 0.5 * val_s3)
