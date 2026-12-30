"""Unified local & AWS Braket execution engine with BudgetGuard and QEM."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

if not __package__:
    _sub_root = str(Path(__file__).resolve().parent.parent)
    if _sub_root not in sys.path:
        sys.path.insert(0, _sub_root)
    from braket_qw_hardware.budget import BRAKET_PRICING, BudgetGuard
    from braket_qw_hardware.compiler import (
        GateOp,
        compile_to_gate_ops,
        fold_gate_ops_global,
        gate_ops_to_braket_circuit,
    )
    from braket_qw_hardware.ir import QuantumWalkResult, SpinHamiltonianIR, evaluate_all_energies
    from braket_qw_hardware.qem import (
        apply_marginal_readout_mitigation,
        build_readout_calibration_ops,
        compute_mean_z,
        counts_to_probs,
        extrapolate_zne_linear,
        fit_tensor_readout_calibration,
        select_cvar_bitstrings,
    )
else:
    from .budget import BRAKET_PRICING, BudgetGuard
    from .compiler import (
        GateOp,
        compile_to_gate_ops,
        fold_gate_ops_global,
        gate_ops_to_braket_circuit,
    )
    from .ir import QuantumWalkResult, SpinHamiltonianIR, evaluate_all_energies
    from .qem import (
        apply_marginal_readout_mitigation,
        build_readout_calibration_ops,
        compute_mean_z,
        counts_to_probs,
        extrapolate_zne_linear,
        fit_tensor_readout_calibration,
        select_cvar_bitstrings,
    )

try:
    from braket.circuits import Circuit as BraketCircuit
    from braket.circuits.noises import BitFlip, Depolarizing
    from braket.devices import LocalSimulator
except ImportError:  # pragma: no cover
    BraketCircuit = None  # type: ignore[assignment,misc]
    BitFlip = None  # type: ignore[assignment,misc]
    Depolarizing = None  # type: ignore[assignment,misc]
    LocalSimulator = None  # type: ignore[assignment,misc]


def _simulate_gate_ops_numpy_sv(ops: list[GateOp], n_qubits: int) -> np.ndarray:
    """Exact big-endian statevector simulator for GateOp lists (qubit 0 = MSB)."""
    n_states = 1 << n_qubits
    psi = np.zeros(n_states, dtype=np.complex128)
    psi[0] = 1.0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    for op in ops:
        if op.name == "h":
            q = op.qubits[0]
            stride = 1 << (n_qubits - 1 - q)
            v = psi.reshape(-1, 2, stride)
            p0 = v[:, 0, :].copy()
            p1 = v[:, 1, :].copy()
            v[:, 0, :] = (p0 + p1) * inv_sqrt2
            v[:, 1, :] = (p0 - p1) * inv_sqrt2
        elif op.name == "rz":
            q = op.qubits[0]
            th = float(op.angle)  # type: ignore[arg-type]
            stride = 1 << (n_qubits - 1 - q)
            v = psi.reshape(-1, 2, stride)
            v[:, 0, :] *= np.exp(-0.5j * th)
            v[:, 1, :] *= np.exp(+0.5j * th)
        elif op.name == "rx":
            q = op.qubits[0]
            th = float(op.angle)  # type: ignore[arg-type]
            c, s = math.cos(0.5 * th), -1j * math.sin(0.5 * th)
            stride = 1 << (n_qubits - 1 - q)
            v = psi.reshape(-1, 2, stride)
            p0 = v[:, 0, :].copy()
            p1 = v[:, 1, :].copy()
            v[:, 0, :] = c * p0 + s * p1
            v[:, 1, :] = s * p0 + c * p1
        elif op.name == "cnot":
            ctrl, targ = op.qubits
            c_mask = 1 << (n_qubits - 1 - ctrl)
            t_mask = 1 << (n_qubits - 1 - targ)
            idx = np.arange(n_states, dtype=np.int64)
            active = (idx & c_mask) != 0
            swap0 = idx[active & ((idx & t_mask) == 0)]
            swap1 = swap0 | t_mask
            tmp = psi[swap0].copy()
            psi[swap0] = psi[swap1]
            psi[swap1] = tmp
        elif op.name == "zz":
            q0, q1 = op.qubits
            th = float(op.angle)  # type: ignore[arg-type]
            m0 = 1 << (n_qubits - 1 - q0)
            m1 = 1 << (n_qubits - 1 - q1)
            idx = np.arange(n_states, dtype=np.int64)
            same = ((idx & m0) != 0) == ((idx & m1) != 0)
            psi *= np.where(same, np.exp(-0.5j * th), np.exp(+0.5j * th))
        else:
            raise ValueError(f"NumPy fallback does not support gate '{op.name}'")

    probs = np.abs(psi) ** 2
    return probs / max(float(np.sum(probs)), 1e-15)


def _attach_braket_noise(
    circ: Any,
    n_qubits: int,
    *,
    p1q: float = 0.001,
    p2q: float = 0.01,
    p_readout: float = 0.02,
) -> Any:
    """Attach depolarizing 1q/2q gate noise + readout BitFlip noise to a Braket Circuit."""
    noisy = BraketCircuit()
    for instr in circ.instructions:
        noisy.add_instruction(instr)
        targets = list(instr.target)
        if len(targets) == 1 and p1q > 0.0:
            noisy.apply_gate_noise(Depolarizing(probability=p1q), target_qubits=targets[0])
        elif len(targets) == 2 and p2q > 0.0:
            noisy.depolarizing(targets[0], probability=p2q)
            noisy.depolarizing(targets[1], probability=p2q)
    if p_readout > 0.0:
        for q in range(n_qubits):
            noisy.bit_flip(q, probability=p_readout)
    return noisy


def _run_braket_local_ops(
    ops: list[GateOp],
    n_qubits: int,
    *,
    backend: str,
    shots: int,
    p1q: float,
    p2q: float,
    p_readout: float,
    seed: int,
) -> tuple[dict[str, int], np.ndarray | None]:
    """Run GateOp list on Braket LocalSimulator (or NumPy fallback)."""
    rng = np.random.default_rng(seed)

    if backend == "local_sv":
        if LocalSimulator is not None and shots == 0:
            circ = gate_ops_to_braket_circuit(ops)
            circ.probability()
            dev = LocalSimulator("braket_sv")
            res = dev.run(circ, shots=0).result()
            probs = np.asarray(res.values[0], dtype=np.float64)
            return {}, probs
        if LocalSimulator is not None and shots > 0:
            circ = gate_ops_to_braket_circuit(ops)
            dev = LocalSimulator("braket_sv")
            res = dev.run(circ, shots=shots).result()
            counts = {str(k): int(v) for k, v in res.measurement_counts.items()}
            return counts, None
        probs = _simulate_gate_ops_numpy_sv(ops, n_qubits)
        if shots == 0:
            return {}, probs
        draws = rng.choice(1 << n_qubits, size=shots, p=probs)
        uniq, cnts = np.unique(draws, return_counts=True)
        counts = {format(int(u), f"0{n_qubits}b"): int(c) for u, c in zip(uniq, cnts)}
        return counts, probs

    if LocalSimulator is not None and n_qubits <= 10:
        circ = gate_ops_to_braket_circuit(ops)
        noisy = _attach_braket_noise(circ, n_qubits, p1q=p1q, p2q=p2q, p_readout=p_readout)
        dev = LocalSimulator("braket_dm")
        res = dev.run(noisy, shots=max(shots, 1)).result()
        counts = {str(k): int(v) for k, v in res.measurement_counts.items()}
        return counts, None

    probs_ideal = _simulate_gate_ops_numpy_sv(ops, n_qubits)
    n_1q = sum(1 for op in ops if len(op.qubits) == 1)
    n_2q = sum(1 for op in ops if len(op.qubits) == 2)
    fidelity = ((1.0 - p1q) ** n_1q) * ((1.0 - p2q) ** n_2q)
    uniform = 1.0 / float(1 << n_qubits)
    probs_depol = fidelity * probs_ideal + (1.0 - fidelity) * uniform

    eff_shots = max(shots, 1)
    draws = rng.choice(1 << n_qubits, size=eff_shots, p=probs_depol)
    counts: dict[str, int] = {}
    for st in draws:
        bits = [((int(st) >> (n_qubits - 1 - q)) & 1) for q in range(n_qubits)]
        if p_readout > 0.0:
            flips = rng.random(n_qubits) < p_readout
            bits = [b ^ int(f) for b, f in zip(bits, flips)]
        bs = "".join("1" if b else "0" for b in bits)
        counts[bs] = counts.get(bs, 0) + 1
    return counts, None


class QuantumBackendExecutor:
    """High-level executor combining compilation, BudgetGuard, execution, and QEM."""

    def __init__(self, budget_guard: BudgetGuard | None = None) -> None:
        self.budget_guard = budget_guard or BudgetGuard()

    def run(
        self,
        ir: SpinHamiltonianIR,
        *,
        backend: str = "local_sv",
        shots: int = 1000,
        dry_run: bool = True,
        use_native_zz: bool = False,
        apply_readout_qem: bool = False,
        cvar_alpha: float = 0.10,
        top_k: int = 16,
        min_hamming: int = 2,
        p1q_noise: float = 0.001,
        p2q_noise: float = 0.01,
        p_readout_noise: float = 0.02,
        seed: int = 42,
    ) -> QuantumWalkResult:
        ops, prov = compile_to_gate_ops(ir, use_native_zz=use_native_zz)
        prov["platform"] = "trapped_ion" if "ionq" in backend else "superconducting"
        prov["backend"] = backend

        n_tasks = 3 if apply_readout_qem else 1
        est_cost = self.budget_guard.check_and_authorize(
            backend,
            shots,
            n_tasks=n_tasks,
            dry_run=dry_run,
        )

        pricing = BRAKET_PRICING[backend]
        if (pricing.is_paid_qpu or backend in ("aws_dm1", "aws_sv1")) and dry_run:
            self.budget_guard.record(
                backend=backend,
                shots=shots,
                estimated_cost_usd=est_cost,
                dry_run=True,
                target_id=ir.target_id,
                extra={"n_tasks": n_tasks, "n_2q_gates": prov["n_2q_gates"]},
            )
            return QuantumWalkResult(
                backend=backend,
                shots=shots,
                raw_counts={},
                mitigated_probs={},
                cvar_top_bitstrings=[],
                cvar_energy=0.0,
                mean_z=[0.0] * ir.n_qubits,
                hardware_provenance=prov,
                estimated_cost_usd=est_cost,
                task_arn=None,
                dry_run=True,
            )

        if backend in ("local_sv", "local_dm"):
            raw_counts, exact_probs = _run_braket_local_ops(
                ops,
                ir.n_qubits,
                backend=backend,
                shots=shots,
                p1q=p1q_noise,
                p2q=p2q_noise,
                p_readout=p_readout_noise,
                seed=seed,
            )
            if shots == 0 and exact_probs is not None:
                probs_raw = {format(i, f"0{ir.n_qubits}b"): float(p) for i, p in enumerate(exact_probs) if p > 1e-15}
            else:
                probs_raw = counts_to_probs(raw_counts)

            if apply_readout_qem and shots > 0:
                cal0_ops, cal1_ops = build_readout_calibration_ops(ir.n_qubits)
                c0, _ = _run_braket_local_ops(
                    cal0_ops,
                    ir.n_qubits,
                    backend=backend,
                    shots=shots,
                    p1q=p1q_noise,
                    p2q=p2q_noise,
                    p_readout=p_readout_noise,
                    seed=seed + 101,
                )
                c1, _ = _run_braket_local_ops(
                    cal1_ops,
                    ir.n_qubits,
                    backend=backend,
                    shots=shots,
                    p1q=p1q_noise,
                    p2q=p2q_noise,
                    p_readout=p_readout_noise,
                    seed=seed + 202,
                )
                cal_mats = fit_tensor_readout_calibration(c0, c1, ir.n_qubits)
                mean_z, mit_probs = apply_marginal_readout_mitigation(probs_raw, cal_mats)
            else:
                mit_probs = probs_raw
                mean_z = compute_mean_z(mit_probs, ir.n_qubits)

            cvar_e, top_bs = select_cvar_bitstrings(
                mit_probs, ir, alpha=cvar_alpha, top_k=top_k, min_hamming=min_hamming
            )
            self.budget_guard.record(
                backend=backend,
                shots=shots,
                estimated_cost_usd=0.0,
                dry_run=dry_run,
                target_id=ir.target_id,
                extra={"n_2q_gates": prov["n_2q_gates"], "cvar_energy": round(cvar_e, 5)},
            )
            return QuantumWalkResult(
                backend=backend,
                shots=shots,
                raw_counts=raw_counts,
                mitigated_probs=mit_probs,
                cvar_top_bitstrings=top_bs,
                cvar_energy=cvar_e,
                mean_z=mean_z,
                hardware_provenance=prov,
                estimated_cost_usd=0.0,
                task_arn=None,
                dry_run=dry_run,
            )

        from braket.aws import AwsDevice

        if not pricing.device_arn:
            raise ValueError(f"No AWS ARN configured for backend '{backend}'.")
        circ = gate_ops_to_braket_circuit(ops)
        device = AwsDevice(pricing.device_arn)
        task = device.run(circ, shots=shots)
        res = task.result()
        raw_counts = {str(k): int(v) for k, v in res.measurement_counts.items()}
        probs_raw = counts_to_probs(raw_counts)
        mean_z = compute_mean_z(probs_raw, ir.n_qubits)
        cvar_e, top_bs = select_cvar_bitstrings(probs_raw, ir, alpha=cvar_alpha, top_k=top_k, min_hamming=min_hamming)
        self.budget_guard.record(
            backend=backend,
            shots=shots,
            estimated_cost_usd=est_cost,
            dry_run=False,
            target_id=ir.target_id,
            task_arn=task.id,
            extra={"n_2q_gates": prov["n_2q_gates"]},
        )
        return QuantumWalkResult(
            backend=backend,
            shots=shots,
            raw_counts=raw_counts,
            mitigated_probs=probs_raw,
            cvar_top_bitstrings=top_bs,
            cvar_energy=cvar_e,
            mean_z=mean_z,
            hardware_provenance=prov,
            estimated_cost_usd=est_cost,
            task_arn=task.id,
            dry_run=False,
        )

    def run_zne_local_demo(
        self,
        ir: SpinHamiltonianIR,
        *,
        shots: int = 2000,
        p1q_noise: float = 0.001,
        p2q_noise: float = 0.005,
        p_readout_noise: float = 0.02,
        seed: int = 42,
    ) -> dict[str, float]:
        """Run 2-point (s=1, 3) global unitary-folding ZNE on mean energy locally."""
        ops1, _ = compile_to_gate_ops(ir)
        ops3 = fold_gate_ops_global(ops1, scale_factor=3)
        e_all = evaluate_all_energies(ir)

        def _mean_e(ops_run: list[GateOp], run_seed: int) -> float:
            cnts, _ = _run_braket_local_ops(
                ops_run,
                ir.n_qubits,
                backend="local_dm",
                shots=shots,
                p1q=p1q_noise,
                p2q=p2q_noise,
                p_readout=p_readout_noise,
                seed=run_seed,
            )
            probs = counts_to_probs(cnts)
            return sum(p * float(e_all[int(bs, 2)]) for bs, p in probs.items())

        _, probs_ideal = _run_braket_local_ops(
            ops1, ir.n_qubits, backend="local_sv", shots=0, p1q=0.0, p2q=0.0, p_readout=0.0, seed=seed
        )
        e_ideal = float(np.dot(probs_ideal, e_all)) if probs_ideal is not None else 0.0
        e_s1 = _mean_e(ops1, seed)
        e_s3 = _mean_e(ops3, seed + 1)
        e_zne = extrapolate_zne_linear(e_s1, e_s3)
        return {
            "e_ideal": round(e_ideal, 5),
            "e_noisy_s1": round(e_s1, 5),
            "e_noisy_s3": round(e_s3, 5),
            "e_zne_linear": round(e_zne, 5),
        }
