"""Zero-ancilla Pauli-Z Phase-Gadget compiler to Amazon Braket Circuits + provenance audit."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if not __package__:
    _sub_root = str(Path(__file__).resolve().parent.parent)
    if _sub_root not in sys.path:
        sys.path.insert(0, _sub_root)
    from braket_qw_hardware.ir import SpinHamiltonianIR
else:
    from .ir import SpinHamiltonianIR

try:
    from braket.circuits import Circuit as BraketCircuit
except ImportError:  # pragma: no cover
    BraketCircuit = None  # type: ignore[assignment,misc]


@dataclass(frozen=True)
class GateOp:
    """SDK-independent elementary gate instruction for exact accounting & offline testing."""

    name: str
    qubits: tuple[int, ...]
    angle: float | None = None


def _schedule_commuting_2q_edges(
    edges: list[tuple[tuple[int, int], float]],
) -> list[tuple[tuple[int, int], float]]:
    """Greedy edge-coloring scheduler to pack commuting ZZ terms into parallel 2q layers."""
    remaining = list(edges)
    scheduled: list[tuple[tuple[int, int], float]] = []
    while remaining:
        used: set[int] = set()
        next_rem: list[tuple[tuple[int, int], float]] = []
        for item in remaining:
            (i, j), _ = item
            if i not in used and j not in used:
                scheduled.append(item)
                used.add(i)
                used.add(j)
            else:
                next_rem.append(item)
        remaining = next_rem
    return scheduled


def compile_to_gate_ops(
    ir: SpinHamiltonianIR,
    *,
    use_native_zz: bool = False,
) -> tuple[list[GateOp], dict[str, Any]]:
    """Compile ``SpinHamiltonianIR`` into elementary gate list + evalpipe provenance."""
    n = ir.n_qubits
    ops: list[GateOp] = []
    q_depth_2q = [0] * n

    for q in range(n):
        ops.append(GateOp("h", (q,)))

    n_1q = n
    n_2q = 0

    def _add_2q(name: str, q0: int, q1: int, angle: float | None = None) -> None:
        nonlocal n_2q
        ops.append(GateOp(name, (q0, q1), angle))
        n_2q += 1
        d = max(q_depth_2q[q0], q_depth_2q[q1]) + 1
        q_depth_2q[q0] = d
        q_depth_2q[q1] = d

    scheduled_2q = _schedule_commuting_2q_edges(sorted(ir.J.items()))

    for gamma_t, beta_t in zip(ir.gammas, ir.betas):
        for i, c in sorted(ir.h.items()):
            theta = 2.0 * float(gamma_t) * float(c)
            if abs(theta) > 1e-15:
                ops.append(GateOp("rz", (i,), theta))
                n_1q += 1

        for (i, j), c in scheduled_2q:
            theta = 2.0 * float(gamma_t) * float(c)
            if abs(theta) <= 1e-15:
                continue
            if use_native_zz:
                _add_2q("zz", i, j, theta)
            else:
                _add_2q("cnot", i, j)
                ops.append(GateOp("rz", (j,), theta))
                n_1q += 1
                _add_2q("cnot", i, j)

        for (i, j, k), c in sorted(ir.K.items()):
            theta = 2.0 * float(gamma_t) * float(c)
            if abs(theta) <= 1e-15:
                continue
            _add_2q("cnot", i, j)
            _add_2q("cnot", j, k)
            ops.append(GateOp("rz", (k,), theta))
            n_1q += 1
            _add_2q("cnot", j, k)
            _add_2q("cnot", i, j)

        if ir.mixer == "rx":
            rx_angle = -2.0 * float(beta_t)
            for q in range(n):
                ops.append(GateOp("rx", (q,), rx_angle))
                n_1q += 1
        elif ir.mixer == "xy_ring":
            xy_angle = -2.0 * float(beta_t)
            for parity in (0, 1):
                for q in range(parity, n - 1, 2):
                    _add_2q("xx", q, q + 1, xy_angle)
                    _add_2q("yy", q, q + 1, xy_angle)

    depth_2q = max(q_depth_2q) if q_depth_2q else 0
    hardware_tier = "5A_NISQ" if (n <= 16 and n_2q <= 500 and depth_2q <= 120) else "5A_Mid_NISQ"
    gate_basis = ["h", "rz", "rx", "zz" if use_native_zz else "cx"]
    if ir.mixer == "xy_ring":
        gate_basis.extend(["xx", "yy"])

    provenance: dict[str, Any] = {
        "n_qubits": n,
        "p_steps": ir.p_steps,
        "n_1q_gates": n_1q,
        "n_2q_gates": n_2q,
        "depth_2q": depth_2q,
        "data_loading_2q_gates": 0,
        "evolution_2q_gates": n_2q,
        "n_2body_terms": len(ir.J),
        "n_3body_terms": len(ir.K),
        "gate_basis": gate_basis,
        "opaque_multi_qubit_unitary": False,
        "hardware_tier": hardware_tier,
        "compilation_method": f"pauli_z_phase_gadget_p{ir.p_steps}_{ir.mixer}",
    }
    return ops, provenance


def gate_ops_to_braket_circuit(ops: list[GateOp]) -> Any:
    """Materialize ``GateOp`` list into a real ``braket.circuits.Circuit``."""
    if BraketCircuit is None:
        raise ImportError("amazon-braket-sdk is not installed. Install with `pip install amazon-braket-sdk`.")
    circ = BraketCircuit()
    for op in ops:
        if op.name == "h":
            circ.h(op.qubits[0])
        elif op.name == "rz":
            circ.rz(op.qubits[0], float(op.angle))  # type: ignore[arg-type]
        elif op.name == "rx":
            circ.rx(op.qubits[0], float(op.angle))  # type: ignore[arg-type]
        elif op.name == "cnot":
            circ.cnot(op.qubits[0], op.qubits[1])
        elif op.name == "zz":
            circ.zz(op.qubits[0], op.qubits[1], float(op.angle))  # type: ignore[arg-type]
        elif op.name == "xx":
            circ.xx(op.qubits[0], op.qubits[1], float(op.angle))  # type: ignore[arg-type]
        elif op.name == "yy":
            circ.yy(op.qubits[0], op.qubits[1], float(op.angle))  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unsupported gate op '{op.name}'")
    return circ


def compile_ising_qw_to_braket(
    ir: SpinHamiltonianIR,
    *,
    platform: str = "superconducting",
    use_native_zz: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Compile ``SpinHamiltonianIR`` to an Amazon Braket ``Circuit`` + provenance dict."""
    ops, provenance = compile_to_gate_ops(ir, use_native_zz=use_native_zz)
    provenance["platform"] = platform
    circuit = gate_ops_to_braket_circuit(ops)
    return circuit, provenance


def fold_gate_ops_global(ops: list[GateOp], scale_factor: int = 3) -> list[GateOp]:
    """Digital unitary folding ``U -> U (U^dag U)^k`` for Zero-Noise Extrapolation (ZNE)."""
    if scale_factor < 1 or scale_factor % 2 == 0:
        raise ValueError(f"Global unitary folding requires an odd positive integer, got {scale_factor}")
    if scale_factor == 1:
        return list(ops)

    inv_ops: list[GateOp] = []
    for op in reversed(ops):
        if op.name in ("h", "cnot"):
            inv_ops.append(op)
        else:
            inv_ops.append(GateOp(op.name, op.qubits, -float(op.angle)))  # type: ignore[arg-type]

    folded = list(ops)
    n_folds = (scale_factor - 1) // 2
    for _ in range(n_folds):
        folded.extend(inv_ops)
        folded.extend(ops)
    return folded
