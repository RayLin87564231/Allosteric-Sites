"""Structure-free unit tests for ``submissions/braket_qw_hardware/ir.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

if not __package__:
    _SUB_ROOT = str(Path(__file__).resolve().parent.parent)
    if _SUB_ROOT not in sys.path:
        sys.path.insert(0, _SUB_ROOT)
    from braket_qw_hardware.ir import (
        SpinHamiltonianIR,
        evaluate_all_energies,
        evaluate_bitstring_energy,
        from_qca_backbone_arrays,
        from_qca_coupled_arrays,
    )
else:
    from .ir import (
        SpinHamiltonianIR,
        evaluate_all_energies,
        evaluate_bitstring_energy,
        from_qca_backbone_arrays,
        from_qca_coupled_arrays,
    )


def test_ir_json_roundtrip_and_parseval_std() -> None:
    ir = SpinHamiltonianIR(
        n_qubits=6,
        h={0: 0.7, 2: -0.4, 5: 1.1},
        J={(0, 1): -0.5, (2, 4): 0.8},
        K={(0, 2, 5): 0.35},
        gammas=(0.3, 0.7),
        betas=(0.6, 0.2),
        target_id="KRAS_4OBE_test",
    )
    restored = SpinHamiltonianIR.from_json(ir.to_json())
    assert restored == ir

    e_all = evaluate_all_energies(ir)
    mu_ana, std_ana = ir.analytical_mean_std()
    assert abs(mu_ana - float(np.mean(e_all))) < 1e-13
    assert abs(std_ana - float(np.std(e_all))) < 1e-13

    for idx in (0, 7, 42, 63):
        bs = format(idx, "06b")
        assert abs(evaluate_bitstring_energy(ir, bs) - float(e_all[idx])) < 1e-13


def test_ir_validation_and_backbone_conversion() -> None:
    with pytest.raises(ValueError):
        SpinHamiltonianIR(n_qubits=4, J={(2, 1): 0.5})
    with pytest.raises(ValueError):
        SpinHamiltonianIR(n_qubits=4, h={0: float("nan")})
    with pytest.raises(ValueError):
        SpinHamiltonianIR(n_qubits=4, gammas=(0.1, 0.2), betas=(0.1,))

    rng = np.random.default_rng(7)
    m_out = rng.normal(0.0, 1.0, size=6)
    raw = rng.normal(0.0, 0.4, size=(6, 6))
    g_flank = 0.5 * (raw + raw.T)
    np.fill_diagonal(g_flank, 0.0)
    ir = from_qca_backbone_arrays(m_out, g_flank, p_steps=4, target_id="conv_6q")
    mu, std = ir.analytical_mean_std()
    assert abs(mu) < 1e-13
    assert abs(std - 1.0) < 1e-12


def test_coupled_exact_2body_expansion_and_tanh_correlation() -> None:
    """Verify exact 2-body Pauli-Z algebra (< 1e-12) and > 0.95 correlation with tanh version."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(123)
    k_mode, k_rot = 8, 6
    m_out = rng.normal(0.0, 1.0, size=k_mode)
    raw = rng.normal(0.0, 0.35, size=(k_mode, k_mode))
    g_flank = 0.5 * (raw + raw.T)
    np.fill_diagonal(g_flank, 0.0)
    proj_gk = rng.normal(0.0, 0.35, size=(k_mode, k_rot))
    clash = np.zeros((k_rot, k_rot), dtype=np.float64)
    clash[0, 1] = clash[1, 0] = 0.30
    clash[2, 4] = clash[4, 2] = 0.30

    ir_raw = from_qca_coupled_arrays(m_out, g_flank, proj_gk, clash_matrix=clash, p_steps=8, standardize=False)
    assert len(ir_raw.K) == 0  # Strictly pure 2-body Ising
    e_ir = evaluate_all_energies(ir_raw)

    # Compare directly against explicit bitstring formula (big-endian: qubit 0 = MSB)
    k_tot = k_mode + k_rot
    n_states = 1 << k_tot
    idx = np.arange(n_states, dtype=np.int64)
    bits = np.stack([(idx >> (k_tot - 1 - q)) & 1 for q in range(k_tot)], axis=1)
    s_mode = np.where(bits[:, :k_mode] == 1, 1.0, -1.0)
    b_rot = bits[:, k_mode:].astype(np.float64)

    e_mode = -(s_mode @ m_out) + 0.35 * np.einsum("sk,kl,sl->s", s_mode, g_flank, s_mode)
    e_lin = e_mode + 0.10 * np.sum(b_rot, axis=1)
    e_tanh = e_mode + 0.10 * np.sum(b_rot, axis=1)
    for j in range(k_rot):
        syn = s_mode @ proj_gk[:, j]
        sigma_j = float(np.sqrt(np.sum(proj_gk[:, j] ** 2)))
        alpha_j = 1.0 / float(np.sqrt(1.0 + sigma_j * sigma_j))
        e_lin = e_lin - 0.65 * b_rot[:, j] * (0.40 + alpha_j * syn)
        e_tanh = e_tanh - 0.65 * b_rot[:, j] * (0.40 + np.tanh(syn))
    for a in range(k_rot):
        for b_i in range(a + 1, k_rot):
            if clash[a, b_i] > 0.0:
                e_lin = e_lin + clash[a, b_i] * b_rot[:, a] * b_rot[:, b_i]
                e_tanh = e_tanh + clash[a, b_i] * b_rot[:, a] * b_rot[:, b_i]

    assert float(np.max(np.abs(e_ir - e_lin))) < 1e-12
    rho = float(spearmanr(e_ir, e_tanh).statistic)
    assert rho > 0.95, f"Expected Spearman rho > 0.95 vs tanh, got {rho:.4f}"
