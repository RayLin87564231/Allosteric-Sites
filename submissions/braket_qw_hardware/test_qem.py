"""Structure-free unit tests for ``submissions/braket_qw_hardware/qem.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

if not __package__:
    _SUB_ROOT = str(Path(__file__).resolve().parent.parent)
    if _SUB_ROOT not in sys.path:
        sys.path.insert(0, _SUB_ROOT)
    from braket_qw_hardware.ir import SpinHamiltonianIR
    from braket_qw_hardware.qem import (
        apply_marginal_readout_mitigation,
        build_readout_calibration_ops,
        counts_to_probs,
        extrapolate_zne_linear,
        fit_tensor_readout_calibration,
        select_cvar_bitstrings,
    )
else:
    from .ir import SpinHamiltonianIR
    from .qem import (
        apply_marginal_readout_mitigation,
        build_readout_calibration_ops,
        counts_to_probs,
        extrapolate_zne_linear,
        fit_tensor_readout_calibration,
        select_cvar_bitstrings,
    )


def test_readout_mitigation_cvar_and_zne() -> None:
    ops0, ops1 = build_readout_calibration_ops(2)
    assert len(ops0) == 0
    assert len(ops1) == 2

    # 10% symmetric readout flip on 2 qubits
    cal_mats = fit_tensor_readout_calibration(
        {"00": 810, "01": 90, "10": 90, "11": 10}, {"11": 810, "10": 90, "01": 90, "00": 10}, 2
    )
    raw_probs = counts_to_probs({"00": 810, "01": 90, "10": 90, "11": 10})
    mean_z, mit_probs = apply_marginal_readout_mitigation(raw_probs, cal_mats)
    assert mean_z[0] == pytest.approx(1.0, abs=1e-6)
    assert mean_z[1] == pytest.approx(1.0, abs=1e-6)
    assert abs(sum(mit_probs.values()) - 1.0) < 1e-12

    ir = SpinHamiltonianIR(n_qubits=2, h={0: -1.0, 1: -1.0}, J={(0, 1): 0.25})
    cvar_e, picked = select_cvar_bitstrings(raw_probs, ir, alpha=0.20, top_k=2, min_hamming=1)
    assert picked[0] == "00"
    assert cvar_e == pytest.approx(-1.75)

    assert extrapolate_zne_linear(-2.0, -1.0) == pytest.approx(-2.5)
