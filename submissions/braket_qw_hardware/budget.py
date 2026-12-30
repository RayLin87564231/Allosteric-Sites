"""Strict AWS Braket USD budget estimator, hard spending lock, and JSONL ledger."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class BudgetExceededError(RuntimeError):
    """Raised when a requested quantum task would exceed the configured USD cap."""


@dataclass(frozen=True)
class DevicePricing:
    per_task_usd: float
    per_shot_usd: float
    min_shots: int = 1
    min_mitigated_shots: int = 1
    is_paid_qpu: bool = True
    device_arn: str = ""


BRAKET_PRICING: dict[str, DevicePricing] = {
    "local_sv": DevicePricing(0.0, 0.0, is_paid_qpu=False),
    "local_dm": DevicePricing(0.0, 0.0, is_paid_qpu=False),
    "aws_dm1": DevicePricing(
        0.0,
        0.0,
        is_paid_qpu=False,
        device_arn="arn:aws:braket:::device/quantum-simulator/amazon/dm1",
    ),
    "aws_sv1": DevicePricing(
        0.0,
        0.0,
        is_paid_qpu=False,
        device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
    ),
    "aws_rigetti_ankaa": DevicePricing(
        0.30,
        0.00090,
        is_paid_qpu=True,
        device_arn="arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3",
    ),
    "aws_rigetti_cepheus": DevicePricing(0.30, 0.000425, is_paid_qpu=True),
    "aws_iqm_garnet": DevicePricing(
        0.30,
        0.00145,
        is_paid_qpu=True,
        device_arn="arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
    ),
    "aws_iqm_emerald": DevicePricing(
        0.30,
        0.00160,
        is_paid_qpu=True,
        device_arn="arn:aws:braket:eu-north-1::device/qpu/iqm/Emerald",
    ),
    "aws_ionq_forte": DevicePricing(
        0.30,
        0.08000,
        min_mitigated_shots=2500,
        is_paid_qpu=True,
        device_arn="arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1",
    ),
    "aws_quera_aquila": DevicePricing(
        0.30,
        0.01000,
        is_paid_qpu=True,
        device_arn="arn:aws:braket:us-east-1::device/qpu/quera/Aquila",
    ),
}


class BudgetGuard:
    """Hard USD spending guard with persistent JSONL audit ledger."""

    def __init__(
        self,
        max_budget_usd: float = 950.0,
        ledger_path: str | Path = "outputs/braket_budget_ledger.jsonl",
    ) -> None:
        if max_budget_usd < 0.0:
            raise ValueError("max_budget_usd must be non-negative.")
        self.max_budget_usd = float(max_budget_usd)
        self.ledger_path = Path(ledger_path)

    @staticmethod
    def estimate_task_cost_usd(
        backend: str,
        shots: int,
        *,
        n_tasks: int = 1,
        use_provider_mitigation: bool = False,
        est_sim_minutes: float = 0.0,
    ) -> float:
        if backend not in BRAKET_PRICING:
            raise ValueError(f"Unknown backend '{backend}'. Valid: {sorted(BRAKET_PRICING)}")
        p = BRAKET_PRICING[backend]
        if backend in ("aws_dm1", "aws_sv1"):
            return round(max(0.0, est_sim_minutes) * 0.075 * n_tasks, 6)
        if not p.is_paid_qpu:
            return 0.0
        eff_shots = max(int(shots), p.min_mitigated_shots if use_provider_mitigation else p.min_shots)
        return round(n_tasks * (p.per_task_usd + eff_shots * p.per_shot_usd), 6)

    def spent_usd(self) -> float:
        if not self.ledger_path.is_file():
            return 0.0
        total = 0.0
        with self.ledger_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not rec.get("dry_run", True):
                    total += float(rec.get("estimated_cost_usd", 0.0))
        return round(total, 6)

    def remaining_usd(self) -> float:
        return round(max(0.0, self.max_budget_usd - self.spent_usd()), 6)

    def check_and_authorize(
        self,
        backend: str,
        shots: int,
        *,
        n_tasks: int = 1,
        use_provider_mitigation: bool = False,
        dry_run: bool = True,
    ) -> float:
        est = self.estimate_task_cost_usd(
            backend,
            shots,
            n_tasks=n_tasks,
            use_provider_mitigation=use_provider_mitigation,
        )
        spent = self.spent_usd()
        if (not dry_run) and (spent + est > self.max_budget_usd + 1e-9):
            raise BudgetExceededError(
                f"Blocked {backend} ({n_tasks} task x {shots} shots, est=${est:.2f}): "
                f"spent=${spent:.2f} + est=${est:.2f} > cap=${self.max_budget_usd:.2f}"
            )
        return est

    def record(
        self,
        *,
        backend: str,
        shots: int,
        estimated_cost_usd: float,
        dry_run: bool,
        target_id: str = "",
        task_arn: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "backend": backend,
            "shots": int(shots),
            "estimated_cost_usd": round(float(estimated_cost_usd), 6),
            "dry_run": bool(dry_run),
            "target_id": target_id,
            "task_arn": task_arn,
            "extra": extra or {},
        }
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
