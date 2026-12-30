"""Hardware-aware edge sparsification for Ising/PUBO Hamiltonians."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import spearmanr

if not __package__:
    _sub_root = str(Path(__file__).resolve().parent.parent)
    if _sub_root not in sys.path:
        sys.path.insert(0, _sub_root)
    from braket_qw_hardware.ir import SpinHamiltonianIR, evaluate_all_energies
else:
    from .ir import SpinHamiltonianIR, evaluate_all_energies

TopologyType = Literal["all_to_all", "iqm_grid"]


def _grid_neighbors(n_qubits: int) -> set[tuple[int, int]]:
    """Build nearest-neighbor edges on a compact 2D rectangular grid (IQM-like)."""
    cols = math.ceil(math.sqrt(n_qubits))
    edges: set[tuple[int, int]] = set()
    for q in range(n_qubits):
        _r, c = divmod(q, cols)
        if c + 1 < cols and q + 1 < n_qubits:
            edges.add((q, q + 1))
        if q + cols < n_qubits:
            edges.add((q, q + cols))
    return edges


def prune_hamiltonian(
    ir: SpinHamiltonianIR,
    *,
    max_2q_edges: int | None = 24,
    max_3q_edges: int | None = 0,
    max_degree: int | None = None,
    topology: TopologyType = "all_to_all",
    restandardize: bool = True,
) -> tuple[SpinHamiltonianIR, dict[str, Any]]:
    """Prune 2-body and 3-body couplings to fit NISQ two-qubit gate and depth budgets."""
    orig_2q = len(ir.J)
    orig_3q = len(ir.K)

    if topology == "iqm_grid":
        allowed = _grid_neighbors(ir.n_qubits)
        cand_2q = [(e, v) for e, v in ir.J.items() if e in allowed]
    elif topology == "all_to_all":
        cand_2q = list(ir.J.items())
    else:
        raise ValueError(f"Unsupported topology '{topology}'")

    cand_2q.sort(key=lambda item: (-abs(float(item[1])), item[0]))
    if max_degree is not None:
        deg = [0] * ir.n_qubits
        bounded: list[tuple[tuple[int, int], float]] = []
        for (i, j), v in cand_2q:
            if deg[i] < max_degree and deg[j] < max_degree:
                bounded.append(((i, j), v))
                deg[i] += 1
                deg[j] += 1
                if max_2q_edges is not None and len(bounded) >= max_2q_edges:
                    break
        cand_2q = bounded
    elif max_2q_edges is not None:
        cand_2q = cand_2q[: max(0, int(max_2q_edges))]
    kept_J = dict(cand_2q)

    cand_3q = sorted(ir.K.items(), key=lambda item: (-abs(float(item[1])), item[0]))
    if max_3q_edges is not None:
        cand_3q = cand_3q[: max(0, int(max_3q_edges))]
    kept_K = dict(cand_3q)

    pruned = SpinHamiltonianIR(
        n_qubits=ir.n_qubits,
        h=dict(ir.h),
        J=kept_J,
        K=kept_K,
        gammas=ir.gammas,
        betas=ir.betas,
        mixer=ir.mixer,
        offset=ir.offset,
        target_id=ir.target_id,
        metadata={
            **ir.metadata,
            "pruned": True,
            "topology": topology,
            "orig_2q_edges": orig_2q,
            "kept_2q_edges": len(kept_J),
            "orig_3q_edges": orig_3q,
            "kept_3q_edges": len(kept_K),
        },
    )
    if restandardize and (kept_J or kept_K or ir.h):
        pruned = pruned.standardized()

    orig_w2 = sum(abs(v) ** 2 for v in ir.J.values())
    kept_w2 = sum(abs(v) ** 2 for v in kept_J.values())
    report: dict[str, Any] = {
        "topology": topology,
        "orig_2q_edges": orig_2q,
        "kept_2q_edges": len(kept_J),
        "orig_3q_edges": orig_3q,
        "kept_3q_edges": len(kept_K),
        "retained_2q_energy_frac": round(kept_w2 / orig_w2, 4) if orig_w2 > 1e-15 else 1.0,
    }
    return pruned, report


def evaluate_pruning_fidelity(
    ir_full: SpinHamiltonianIR,
    ir_pruned: SpinHamiltonianIR,
    *,
    top_frac: float = 0.05,
) -> dict[str, float]:
    """Compare full vs. pruned energy landscapes (exact for K <= 16)."""
    if ir_full.n_qubits > 16:
        raise ValueError("Exact landscape fidelity check requires n_qubits <= 16.")
    e_full = evaluate_all_energies(ir_full)
    e_pruned = evaluate_all_energies(ir_pruned)
    rho = float(spearmanr(e_full, e_pruned).statistic)
    q_full = float(np.quantile(e_full, top_frac))
    q_pruned = float(np.quantile(e_pruned, top_frac))
    mask_full = e_full <= q_full
    mask_pruned = e_pruned <= q_pruned
    overlap = float(np.sum(mask_full & mask_pruned)) / max(float(np.sum(mask_full)), 1.0)
    return {
        "spearman_rho": round(rho, 6),
        "top5pct_overlap": round(overlap, 6),
    }
