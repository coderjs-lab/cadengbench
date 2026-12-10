"""Deterministic, evidence-gated DFM measurements and repair contracts."""

from .contracts import (
    DFMCheckContract,
    DFMCheckResult,
    Threshold,
    evaluate_boolean_requirement,
    evaluate_numeric_threshold,
)

__all__ = [
    "DFMCheckContract",
    "DFMCheckResult",
    "Threshold",
    "evaluate_boolean_requirement",
    "evaluate_numeric_threshold",
]
