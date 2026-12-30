"""Structure-free unit tests for ``submissions/braket_qw_hardware/budget.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

if not __package__:
    _SUB_ROOT = str(Path(__file__).resolve().parent.parent)
    if _SUB_ROOT not in sys.path:
        sys.path.insert(0, _SUB_ROOT)
    from braket_qw_hardware.budget import BudgetExceededError, BudgetGuard
else:
    from .budget import BudgetExceededError, BudgetGuard


def test_budget_pricing_dry_run_and_hard_lock(tmp_path: Path) -> None:
    guard = BudgetGuard(max_budget_usd=100.0, ledger_path=tmp_path / "budget.jsonl")
    assert guard.estimate_task_cost_usd("aws_iqm_garnet", shots=1000) == pytest.approx(1.75)
    assert guard.estimate_task_cost_usd("aws_ionq_forte", shots=1000) == pytest.approx(80.30)
    assert guard.estimate_task_cost_usd("aws_ionq_forte", shots=1000, use_provider_mitigation=True) == pytest.approx(
        200.30
    )

    est = guard.check_and_authorize("aws_ionq_forte", shots=2000, dry_run=True)
    assert est == pytest.approx(160.30)
    guard.record(backend="aws_ionq_forte", shots=2000, estimated_cost_usd=est, dry_run=True)
    assert guard.spent_usd() == 0.0

    with pytest.raises(BudgetExceededError):
        guard.check_and_authorize("aws_ionq_forte", shots=2000, dry_run=False)

    guard.record(backend="aws_iqm_garnet", shots=1000, estimated_cost_usd=1.75, dry_run=False)
    assert guard.spent_usd() == pytest.approx(1.75)
    assert guard.remaining_usd() == pytest.approx(98.25)
