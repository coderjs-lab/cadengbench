"""Deterministic hole diameter and depth-ratio checks from fact packets."""

from __future__ import annotations

import math
from typing import Any, Mapping

from cadengbench.manufacturing.evidence import EvidenceRegistry

from .contracts import DFMCheckContract, DFMCheckResult, evaluate_numeric_threshold, not_applicable, unsupported


def check_hole_diameter(
    fact_packet: Mapping[str, Any], contract: DFMCheckContract, evidence: EvidenceRegistry
) -> DFMCheckResult:
    holes = _holes(fact_packet)
    if holes is None:
        return unsupported(contract, "fact packet has no hole inventory", "fact_packet_holes_v1")
    measured = [hole for hole in holes if _finite(hole.get("diameter"))]
    if not measured:
        return not_applicable(
            contract,
            "no deterministically extracted hole has a finite diameter",
            "fact_packet_holes_v1",
            {"hole_count": len(holes)},
        )
    selected = min(measured, key=lambda hole: float(hole["diameter"]))
    return evaluate_numeric_threshold(
        contract,
        evidence,
        float(selected["diameter"]),
        "mm",
        "minimum",
        {
            "minimum_hole_diameter_mm": float(selected["diameter"]),
            "measured_hole_count": len(measured),
            "selected_hole": dict(selected),
        },
        "fact_packet_holes_v1",
        affected_feature_ids=_feature_ids(measured),
        limitations=("Hole extraction does not prove drilling method, thread form, or bottom geometry.",),
    )


def check_hole_depth_ratio(
    fact_packet: Mapping[str, Any], contract: DFMCheckContract, evidence: EvidenceRegistry
) -> DFMCheckResult:
    holes = _holes(fact_packet)
    if holes is None:
        return unsupported(contract, "fact packet has no hole inventory", "fact_packet_holes_v1")
    measured = [hole for hole in holes if _finite(hole.get("depth_to_diameter"))]
    if not measured:
        return not_applicable(
            contract,
            "no deterministically extracted hole has a depth-to-diameter ratio",
            "fact_packet_holes_v1",
            {"hole_count": len(holes)},
        )
    selected = max(measured, key=lambda hole: float(hole["depth_to_diameter"]))
    return evaluate_numeric_threshold(
        contract,
        evidence,
        float(selected["depth_to_diameter"]),
        "ratio",
        "maximum",
        {
            "maximum_hole_depth_to_diameter": float(selected["depth_to_diameter"]),
            "measured_hole_count": len(measured),
            "selected_hole": dict(selected),
        },
        "fact_packet_holes_v1",
        affected_feature_ids=_feature_ids(measured),
        limitations=("Measured ratios do not establish a tooling, setup, or drilling-process plan.",),
    )


def _holes(fact_packet: Mapping[str, Any]) -> list[Mapping[str, Any]] | None:
    inventory = fact_packet.get("hole_and_cavity_inventory")
    if not isinstance(inventory, Mapping):
        return None
    holes = inventory.get("holes")
    if not isinstance(holes, list):
        return None
    return [hole for hole in holes if isinstance(hole, Mapping)]


def _feature_ids(holes: list[Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(str(hole["feature_id"]) for hole in holes if isinstance(hole.get("feature_id"), str))


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )
