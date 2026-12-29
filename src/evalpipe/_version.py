"""Canonical version constants for the evalpipe harness, protocol, dataset, and distilled schemas."""

from __future__ import annotations

HARNESS_VERSION: str = "0.6.1"
__version__: str = HARNESS_VERSION
PROTOCOL_VERSION: str = "3.5"
DATASET_VERSION: str = "1.3"
DISTILLED_SCHEMA_VERSION: str = "4.0.0"

#: Raw ``EvaluationRunReport`` harness versions compatible with ``0.6.1`` comparisons and distillation.
#: ``0.6.1`` makes zero changes to ``strict_deterministic`` per-target score/metric evaluation, so cached
#: ``0.6.0`` raw run reports remain valid inputs alongside ``0.6.1`` runs.
COMPATIBLE_RAW_HARNESS_VERSIONS: frozenset[str] = frozenset({"0.6.0", "0.6.1"})

__all__ = [
    "COMPATIBLE_RAW_HARNESS_VERSIONS",
    "DATASET_VERSION",
    "DISTILLED_SCHEMA_VERSION",
    "HARNESS_VERSION",
    "PROTOCOL_VERSION",
    "__version__",
]
