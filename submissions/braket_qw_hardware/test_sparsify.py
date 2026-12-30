"""Structure-free unit tests for ``submissions/braket_qw_hardware/sparsify.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if not __package__:
    _SUB_ROOT = str(Path(__file__).resolve().parent.parent)
    if _SUB_ROOT not in sys.path:
        sys.path.insert(0, _SUB_ROOT)
    from braket_qw_hardware.compiler import compile_to_gate_ops
    from braket_qw_hardware.ir import from_qca_backbone_arrays
    from braket_qw_hardware.sparsify import evaluate_pruning_fidelity, prune_hamiltonian
else:
    from .compiler import compile_to_gate_ops
    from .ir import from_qca_backbone_arrays
    from .sparsify import evaluate_pruning_fidelity, prune_hamiltonian


def test_sparsification_hits_5a_nisq_and_grid_bounds() -> None:
    rng = np.random.default_rng(42)
    m_out = rng.normal(0.0, 1.0, size=12)
    raw = rng.normal(0.0, 0.4, size=(12, 12))
    g_flank = 0.5 * (raw + raw.T)
    np.fill_diagonal(g_flank, 0.0)

    ir_full = from_qca_backbone_arrays(m_out, g_flank, p_steps=8)
    _, prov_full = compile_to_gate_ops(ir_full)
    assert prov_full["n_2q_gates"] == 8 * 66 * 2

    ir_sparse, rep = prune_hamiltonian(ir_full, max_2q_edges=24, max_degree=5, topology="all_to_all")
    _, prov_sparse = compile_to_gate_ops(ir_sparse)
    assert rep["kept_2q_edges"] == 24
    assert prov_sparse["n_2q_gates"] == 384
    assert prov_sparse["depth_2q"] <= 120
    assert prov_sparse["hardware_tier"] == "5A_NISQ"

    fid = evaluate_pruning_fidelity(ir_full, ir_sparse)
    assert fid["spearman_rho"] > 0.85

    _ir_grid, rep_grid = prune_hamiltonian(ir_full, max_2q_edges=24, topology="iqm_grid")
    assert rep_grid["kept_2q_edges"] <= 17
