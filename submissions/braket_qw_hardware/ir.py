"""Decoupled Intermediate Representation (IR) for sparse Ising/PUBO quantum walks.

Upstream biophysical models emit a pure-JSON ``SpinHamiltonianIR`` containing only
Pauli-Z polynomial terms (1-body ``h``, 2-body ``J``, optional sparse 3-body ``K``).
Downstream sparsification, AWS Braket compilation, QEM, and budget enforcement
consume this IR without any coupling to protein preprocessing.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

MixerType = Literal["rx", "xy_ring"]


@dataclass(frozen=True)
class SpinHamiltonianIR:
    """Canonical Pauli-Z polynomial Hamiltonian IR (Z_i |0> = +|0>, Z_i |1> = -|1>)."""

    n_qubits: int
    h: dict[int, float] = field(default_factory=dict)
    J: dict[tuple[int, int], float] = field(default_factory=dict)
    K: dict[tuple[int, int, int], float] = field(default_factory=dict)
    gammas: tuple[float, ...] = (0.5,)
    betas: tuple[float, ...] = (0.35,)
    mixer: MixerType = "rx"
    offset: float = 0.0
    target_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_qubits <= 0:
            raise ValueError(f"n_qubits must be positive, got {self.n_qubits}")
        if len(self.gammas) == 0 or len(self.gammas) != len(self.betas):
            raise ValueError(
                f"gammas and betas must be non-empty and equal length, got {len(self.gammas)} vs {len(self.betas)}"
            )
        if self.mixer not in ("rx", "xy_ring"):
            raise ValueError(f"Unsupported mixer '{self.mixer}'. Expected 'rx' or 'xy_ring'.")
        for angle in (*self.gammas, *self.betas, self.offset):
            if not math.isfinite(float(angle)):
                raise ValueError(f"Non-finite scalar parameter detected: {angle}")

        for i, v in self.h.items():
            if not (0 <= i < self.n_qubits):
                raise ValueError(f"1-body qubit index out of range: {i}")
            if not math.isfinite(float(v)):
                raise ValueError(f"Non-finite 1-body coeff h[{i}]={v}")

        for (i, j), v in self.J.items():
            if not (0 <= i < j < self.n_qubits):
                raise ValueError(f"2-body indices must satisfy 0 <= i < j < n_qubits, got {(i, j)}")
            if not math.isfinite(float(v)):
                raise ValueError(f"Non-finite 2-body coeff J[{(i, j)}]={v}")

        for (i, j, k), v in self.K.items():
            if not (0 <= i < j < k < self.n_qubits):
                raise ValueError(f"3-body indices must satisfy 0 <= i < j < k < n_qubits, got {(i, j, k)}")
            if not math.isfinite(float(v)):
                raise ValueError(f"Non-finite 3-body coeff K[{(i, j, k)}]={v}")

    @property
    def p_steps(self) -> int:
        return len(self.gammas)

    def analytical_mean_std(self) -> tuple[float, float]:
        """Exact mean and std of E(z) over all 2^K states via Parseval's identity in O(|E|)."""
        var = (
            sum(float(v) ** 2 for v in self.h.values())
            + sum(float(v) ** 2 for v in self.J.values())
            + sum(float(v) ** 2 for v in self.K.values())
        )
        return float(self.offset), math.sqrt(max(var, 0.0))

    def standardized(self) -> SpinHamiltonianIR:
        """Return an analytically z-score standardized copy (mean=0, std=1) in O(|E|) time."""
        _, std = self.analytical_mean_std()
        scale = 1.0 / max(std, 1e-12)
        return SpinHamiltonianIR(
            n_qubits=self.n_qubits,
            h={i: float(v) * scale for i, v in self.h.items() if abs(float(v)) > 0.0},
            J={e: float(v) * scale for e, v in self.J.items() if abs(float(v)) > 0.0},
            K={t: float(v) * scale for t, v in self.K.items() if abs(float(v)) > 0.0},
            gammas=self.gammas,
            betas=self.betas,
            mixer=self.mixer,
            offset=0.0,
            target_id=self.target_id,
            metadata={**self.metadata, "standardized": True, "orig_std": std},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_qubits": self.n_qubits,
            "h": {str(i): float(v) for i, v in sorted(self.h.items())},
            "J": {f"{i},{j}": float(v) for (i, j), v in sorted(self.J.items())},
            "K": {f"{i},{j},{k}": float(v) for (i, j, k), v in sorted(self.K.items())},
            "gammas": [float(g) for g in self.gammas],
            "betas": [float(b) for b in self.betas],
            "mixer": self.mixer,
            "offset": float(self.offset),
            "target_id": self.target_id,
            "metadata": dict(self.metadata),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SpinHamiltonianIR:
        h = {int(k): float(v) for k, v in payload.get("h", {}).items()}
        J = {tuple(int(x) for x in k.split(",")): float(v) for k, v in payload.get("J", {}).items()}
        K = {tuple(int(x) for x in k.split(",")): float(v) for k, v in payload.get("K", {}).items()}
        return cls(
            n_qubits=int(payload["n_qubits"]),
            h=h,
            J=J,  # type: ignore[arg-type]
            K=K,  # type: ignore[arg-type]
            gammas=tuple(float(x) for x in payload["gammas"]),
            betas=tuple(float(x) for x in payload["betas"]),
            mixer=payload.get("mixer", "rx"),
            offset=float(payload.get("offset", 0.0)),
            target_id=str(payload.get("target_id", "")),
            metadata=dict(payload.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, raw: str) -> SpinHamiltonianIR:
        return cls.from_dict(json.loads(raw))


@dataclass(frozen=True)
class QuantumWalkResult:
    """Standardized output returned by all local and AWS Braket execution backends."""

    backend: str
    shots: int
    raw_counts: dict[str, int]
    mitigated_probs: dict[str, float]
    cvar_top_bitstrings: list[str]
    cvar_energy: float
    mean_z: list[float]
    hardware_provenance: dict[str, Any]
    estimated_cost_usd: float
    task_arn: str | None = None
    dry_run: bool = False


def evaluate_bitstring_energy(ir: SpinHamiltonianIR, bitstring: str) -> float:
    """Evaluate exact Pauli-Z energy E(z) for a bitstring 'b_0 b_1 ... b_{n-1}'."""
    if len(bitstring) != ir.n_qubits:
        raise ValueError(f"Expected bitstring length {ir.n_qubits}, got {len(bitstring)}")
    z = [1.0 if ch == "0" else -1.0 for ch in bitstring]
    val = float(ir.offset)
    for i, c in ir.h.items():
        val += c * z[i]
    for (i, j), c in ir.J.items():
        val += c * z[i] * z[j]
    for (i, j, k), c in ir.K.items():
        val += c * z[i] * z[j] * z[k]
    return val


def evaluate_all_energies(ir: SpinHamiltonianIR) -> np.ndarray:
    """Vectorized exact energy over all 2^n_qubits states (big-endian: qubit 0 = MSB)."""
    n = ir.n_qubits
    n_states = 1 << n
    idx = np.arange(n_states, dtype=np.int64)
    z = np.empty((n_states, n), dtype=np.float64)
    for q in range(n):
        bit = (idx >> (n - 1 - q)) & 1
        z[:, q] = np.where(bit == 0, 1.0, -1.0)

    e = np.full(n_states, float(ir.offset), dtype=np.float64)
    for i, c in ir.h.items():
        e += float(c) * z[:, i]
    for (i, j), c in ir.J.items():
        e += float(c) * z[:, i] * z[:, j]
    for (i, j, k), c in ir.K.items():
        e += float(c) * z[:, i] * z[:, j] * z[:, k]
    return e


def from_qca_backbone_arrays(
    m_out: Sequence[float],
    g_flank: np.ndarray,
    *,
    p_steps: int = 8,
    gammas: Sequence[float] | None = None,
    betas: Sequence[float] | None = None,
    flank_weight: float = 0.35,
    standardize: bool = True,
    target_id: str = "",
) -> SpinHamiltonianIR:
    """Convert QCA ``backbone`` arrays into a canonical ``SpinHamiltonianIR``."""
    m_arr = np.asarray(m_out, dtype=np.float64)
    g_arr = np.asarray(g_flank, dtype=np.float64)
    n = int(m_arr.shape[0])
    if g_arr.shape != (n, n):
        raise ValueError(f"Expected g_flank shape {(n, n)}, got {g_arr.shape}")

    g_sym = 0.5 * (g_arr + g_arr.T)
    if gammas is None or betas is None:
        s_grid = np.linspace(0.5 / p_steps, 1.0 - 0.5 / p_steps, p_steps)
        g_sched = tuple(float(0.25 + 1.15 * s) for s in s_grid)
        b_sched = tuple(float(0.80 * (1.0 - 0.72 * s)) for s in s_grid)
    else:
        g_sched = tuple(float(x) for x in gammas)
        b_sched = tuple(float(x) for x in betas)

    h = {k: float(m_arr[k]) for k in range(n) if abs(float(m_arr[k])) > 1e-15}
    J: dict[tuple[int, int], float] = {}
    for k in range(n):
        for l in range(k + 1, n):
            coeff = float(2.0 * flank_weight * g_sym[k, l])
            if abs(coeff) > 1e-15:
                J[(k, l)] = coeff

    ir = SpinHamiltonianIR(
        n_qubits=n,
        h=h,
        J=J,
        gammas=g_sched,
        betas=b_sched,
        mixer="rx",
        offset=0.0,
        target_id=target_id,
        metadata={"source": "qca_backbone", "spin_sign_convention": "s_k = -Z_k"},
    )
    return ir.standardized() if standardize else ir


def from_qca_coupled_arrays(
    m_out: Sequence[float],
    g_flank: np.ndarray,
    proj_gk: np.ndarray,
    *,
    clash_matrix: np.ndarray | None = None,
    p_steps: int = 8,
    gammas: Sequence[float] | None = None,
    betas: Sequence[float] | None = None,
    flank_weight: float = 0.35,
    coup_weight: float = 0.65,
    coup_bias: float = 0.40,
    rot_cost: float = 0.10,
    standardize: bool = True,
    target_id: str = "",
) -> SpinHamiltonianIR:
    """Convert QCA ``coupled`` (mode x gatekeeper) into an exact pure 2-body Ising IR.

    Replaces the non-polynomial ``tanh(syn_j)`` with analytically variance-scaled
    ``alpha_j * syn_j`` where ``alpha_j = 1 / sqrt(1 + sum_k proj_gk[k, j]^2)``,
    guaranteeing ``opaque_multi_qubit_unitary = False`` and native 2-local compilation.
    """
    m_arr = np.asarray(m_out, dtype=np.float64)
    g_arr = np.asarray(g_flank, dtype=np.float64)
    p_arr = np.asarray(proj_gk, dtype=np.float64)
    k_mode = int(m_arr.shape[0])
    if g_arr.shape != (k_mode, k_mode):
        raise ValueError(f"Expected g_flank shape {(k_mode, k_mode)}, got {g_arr.shape}")
    if p_arr.ndim != 2 or p_arr.shape[0] != k_mode:
        raise ValueError(f"Expected proj_gk shape ({k_mode}, k_rot), got {p_arr.shape}")
    k_rot = int(p_arr.shape[1])
    k_tot = k_mode + k_rot

    if clash_matrix is None:
        v_mat = np.zeros((k_rot, k_rot), dtype=np.float64)
    else:
        v_mat = np.asarray(clash_matrix, dtype=np.float64)
        if v_mat.shape != (k_rot, k_rot):
            raise ValueError(f"Expected clash_matrix shape {(k_rot, k_rot)}, got {v_mat.shape}")
        v_mat = 0.5 * (v_mat + v_mat.T)

    g_sym = 0.5 * (g_arr + g_arr.T)
    if gammas is None or betas is None:
        s_grid = np.linspace(0.5 / p_steps, 1.0 - 0.5 / p_steps, p_steps)
        g_sched = tuple(float(0.25 + 1.15 * s) for s in s_grid)
        b_sched = tuple(float(0.80 * (1.0 - 0.72 * s)) for s in s_grid)
    else:
        g_sched = tuple(float(x) for x in gammas)
        b_sched = tuple(float(x) for x in betas)

    h_acc = np.zeros(k_tot, dtype=np.float64)
    J: dict[tuple[int, int], float] = {}
    offset = 0.0

    h_acc[:k_mode] += m_arr

    for k in range(k_mode):
        for l in range(k + 1, k_mode):
            c = float(2.0 * flank_weight * g_sym[k, l])
            if abs(c) > 1e-15:
                J[(k, l)] = c

    for j in range(k_rot):
        rq = k_mode + j
        lin_b = float(rot_cost - coup_weight * coup_bias)
        offset += 0.5 * lin_b
        h_acc[rq] -= 0.5 * lin_b

        sigma_j = float(np.sqrt(np.sum(p_arr[:, j] ** 2)))
        alpha_j = 1.0 / math.sqrt(1.0 + sigma_j * sigma_j)
        for k in range(k_mode):
            a_kj = float(coup_weight * alpha_j * p_arr[k, j])
            if abs(a_kj) <= 1e-15:
                continue
            h_acc[k] += 0.5 * a_kj
            J[(k, rq)] = -0.5 * a_kj

    for a in range(k_rot):
        for b_i in range(a + 1, k_rot):
            v_ab = float(v_mat[a, b_i])
            if abs(v_ab) <= 1e-15:
                continue
            ra, rb = k_mode + a, k_mode + b_i
            offset += 0.25 * v_ab
            h_acc[ra] -= 0.25 * v_ab
            h_acc[rb] -= 0.25 * v_ab
            J[(ra, rb)] = 0.25 * v_ab

    h = {q: float(h_acc[q]) for q in range(k_tot) if abs(float(h_acc[q])) > 1e-15}
    ir = SpinHamiltonianIR(
        n_qubits=k_tot,
        h=h,
        J=J,
        gammas=g_sched,
        betas=b_sched,
        mixer="rx",
        offset=offset,
        target_id=target_id,
        metadata={
            "source": "qca_coupled_exact_2body",
            "k_mode": k_mode,
            "k_rot": k_rot,
            "spin_sign_convention": "s_k=-Z_k; b_j=(1-Z_rj)/2",
        },
    )
    return ir.standardized() if standardize else ir
