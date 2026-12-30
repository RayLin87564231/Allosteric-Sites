"""Structure-free unit tests for ``submissions/braket_qw_hardware/compiler.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

if not __package__:
    _SUB_ROOT = str(Path(__file__).resolve().parent.parent)
    if _SUB_ROOT not in sys.path:
        sys.path.insert(0, _SUB_ROOT)
    from braket_qw_hardware.compiler import compile_to_gate_ops, fold_gate_ops_global
    from braket_qw_hardware.ir import SpinHamiltonianIR
else:
    from .compiler import compile_to_gate_ops, fold_gate_ops_global
    from .ir import SpinHamiltonianIR


def test_compile_gate_counts_and_zne_folding() -> None:
    ir = SpinHamiltonianIR(
        n_qubits=5,
        h={0: 0.4, 3: -0.6},
        J={(0, 2): 0.5, (1, 4): -0.3},
        K={(0, 2, 4): 0.75, (1, 2, 3): -0.45},
        gammas=(0.4, 0.8),
        betas=(0.6, 0.25),
    ).standardized()

    ops, prov = compile_to_gate_ops(ir)
    assert prov["opaque_multi_qubit_unitary"] is False
    assert prov["data_loading_2q_gates"] == 0
    assert prov["n_3body_terms"] == 2
    assert prov["n_2q_gates"] == 2 * (2 * 2 + 2 * 4)

    ops_zz, prov_zz = compile_to_gate_ops(ir, use_native_zz=True)
    assert prov_zz["n_2q_gates"] == 2 * (2 * 1 + 2 * 4)
    assert len(ops_zz) < len(ops)

    folded3 = fold_gate_ops_global(ops, scale_factor=3)
    assert len(folded3) == 3 * len(ops)
    with pytest.raises(ValueError):
        fold_gate_ops_global(ops, scale_factor=2)
