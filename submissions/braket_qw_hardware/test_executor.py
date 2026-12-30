"""Structure-free unit & exact-parity tests for ``submissions/braket_qw_hardware/executor.py``."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

if not __package__:
    _SUB_ROOT = str(Path(__file__).resolve().parent.parent)
    if _SUB_ROOT not in sys.path:
        sys.path.insert(0, _SUB_ROOT)
    from braket_qw_hardware.budget import BudgetExceededError, BudgetGuard
    from braket_qw_hardware.executor import QuantumBackendExecutor
    from braket_qw_hardware.ir import (
        SpinHamiltonianIR,
        evaluate_all_energies,
        from_qca_backbone_arrays,
    )
    from braket_qw_hardware.sparsify import prune_hamiltonian
else:
    from .budget import BudgetExceededError, BudgetGuard
    from .executor import QuantumBackendExecutor
    from .ir import (
        SpinHamiltonianIR,
        evaluate_all_energies,
        from_qca_backbone_arrays,
    )
    from .sparsify import prune_hamiltonian


def _reference_fwht_qw(
    m_out: np.ndarray,
    g_flank: np.ndarray,
    p_steps: int,
    flank_weight: float = 0.35,
) -> np.ndarray:
    """Reference FWHT hypercube quantum walk matching ``quantum_cavity_allostery``."""
    k = len(m_out)
    n_states = 1 << k
    idx = np.arange(n_states, dtype=np.int64)
    s_mode = np.stack([np.where(((idx >> b) & 1) == 1, 1.0, -1.0) for b in range(k)], axis=1)
    e_tot = -(s_mode @ m_out) + flank_weight * np.einsum("sk,kl,sl->s", s_mode, g_flank, s_mode)
    e_std = (e_tot - float(np.mean(e_tot))) / max(float(np.std(e_tot)), 1e-12)

    hw = np.zeros(n_states, dtype=np.float64)
    for b in range(k):
        hw += ((idx >> b) & 1).astype(np.float64)
    eig_x = float(k) - 2.0 * hw

    s_grid = np.linspace(0.5 / p_steps, 1.0 - 0.5 / p_steps, p_steps)
    gammas = 0.25 + 1.15 * s_grid
    betas = 0.80 * (1.0 - 0.72 * s_grid)

    def _fwht(vec: np.ndarray) -> np.ndarray:
        x = vec.astype(np.complex128, copy=True)
        h = 1
        while h < n_states:
            x = x.reshape(-1, 2, h)
            a = x[:, 0, :].copy()
            b = x[:, 1, :]
            x[:, 0, :] = a + b
            x[:, 1, :] = a - b
            x = x.reshape(n_states)
            h <<= 1
        x /= math.sqrt(float(n_states))
        return x

    psi = np.full(n_states, 1.0 / math.sqrt(float(n_states)), dtype=np.complex128)
    for g_t, b_t in zip(gammas, betas):
        psi = psi * np.exp((-1j * g_t) * e_std)
        psi = _fwht(psi)
        psi = psi * np.exp((1j * b_t) * eig_x)
        psi = _fwht(psi)
    probs = np.abs(psi) ** 2
    return probs / float(np.sum(probs))


def test_exact_parity_12q_backbone_and_3body_gadget(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n = 12
    m_out = rng.normal(0.0, 1.0, size=n)
    raw = rng.normal(0.0, 0.4, size=(n, n))
    g_flank = 0.5 * (raw + raw.T)
    np.fill_diagonal(g_flank, 0.0)

    probs_ref = _reference_fwht_qw(m_out, g_flank, p_steps=4)
    ir = from_qca_backbone_arrays(m_out, g_flank, p_steps=4, target_id="parity_12q")
    exe = QuantumBackendExecutor(BudgetGuard(ledger_path=tmp_path / "ledger.jsonl"))
    res = exe.run(ir, backend="local_sv", shots=0, dry_run=True)

    max_diff = 0.0
    for idx_le in range(1 << n):
        bs_be = "".join("1" if ((idx_le >> q) & 1) else "0" for q in range(n))
        max_diff = max(max_diff, abs(float(probs_ref[idx_le]) - res.mitigated_probs.get(bs_be, 0.0)))
    assert max_diff < 1e-12

    ir3 = SpinHamiltonianIR(
        n_qubits=5,
        h={0: 0.4, 3: -0.6},
        J={(0, 2): 0.5, (1, 4): -0.3},
        K={(0, 2, 4): 0.75, (1, 2, 3): -0.45},
        gammas=(0.4, 0.8),
        betas=(0.6, 0.25),
    ).standardized()
    res3 = exe.run(ir3, backend="local_sv", shots=0)

    e_all = evaluate_all_energies(ir3)
    psi = np.full(32, 1.0 / math.sqrt(32.0), dtype=np.complex128)
    for g_t, b_t in zip(ir3.gammas, ir3.betas):
        psi *= np.exp(-1j * g_t * e_all)
        cb, sb = math.cos(b_t), 1j * math.sin(b_t)
        for q in range(5):
            stride = 1 << (4 - q)
            v = psi.reshape(-1, 2, stride)
            p0, p1 = v[:, 0, :].copy(), v[:, 1, :].copy()
            v[:, 0, :] = cb * p0 + sb * p1
            v[:, 1, :] = sb * p0 + cb * p1
    p_ref3 = np.abs(psi) ** 2
    assert max(abs(float(p_ref3[i]) - res3.mitigated_probs.get(format(i, "05b"), 0.0)) for i in range(32)) < 1e-12


def test_executor_dry_run_budget_lock_and_noisy_qem(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    m_out = rng.normal(0.0, 1.0, size=8)
    raw = rng.normal(0.0, 0.4, size=(8, 8))
    g_flank = 0.5 * (raw + raw.T)
    np.fill_diagonal(g_flank, 0.0)
    ir = from_qca_backbone_arrays(m_out, g_flank, p_steps=3, target_id="qem_8q")
    ir_s, _ = prune_hamiltonian(ir, max_2q_edges=12)

    guard = BudgetGuard(max_budget_usd=50.0, ledger_path=tmp_path / "exec_budget.jsonl")
    exe = QuantumBackendExecutor(guard)

    dry = exe.run(ir_s, backend="aws_ionq_forte", shots=1000, dry_run=True)
    assert dry.dry_run is True
    assert dry.estimated_cost_usd == pytest.approx(80.30)
    assert guard.spent_usd() == 0.0

    with pytest.raises(BudgetExceededError):
        exe.run(ir_s, backend="aws_ionq_forte", shots=1000, dry_run=False)

    res = exe.run(
        ir_s,
        backend="local_dm",
        shots=1500,
        apply_readout_qem=True,
        cvar_alpha=0.10,
        top_k=8,
        p1q_noise=0.001,
        p2q_noise=0.008,
        p_readout_noise=0.03,
        seed=42,
    )
    assert len(res.cvar_top_bitstrings) == 8
    assert res.cvar_energy < -1.0
