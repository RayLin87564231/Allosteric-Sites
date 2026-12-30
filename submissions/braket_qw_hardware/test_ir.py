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
    )
else:
    from .ir import (
        SpinHamiltonianIR,
        evaluate_all_energies,
        evaluate_bitstring_energy,
        from_qca_backbone_arrays,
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
