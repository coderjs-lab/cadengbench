"""Body-connectivity measurements with evidence-gated boolean conclusions."""

from __future__ import annotations

from typing import Any, Mapping

from cadengbench.manufacturing.evidence import EvidenceRegistry

from .contracts import DFMCheckContract, DFMCheckResult, evaluate_boolean_requirement, unsupported


def check_body_connectivity(
    fact_packet: Mapping[str, Any], contract: DFMCheckContract, evidence: EvidenceRegistry
) -> DFMCheckResult:
    body_count = fact_packet.get("body_count")
    topology = fact_packet.get("topology_summary")
    if not _positive_integer(body_count) or not isinstance(topology, Mapping):
        return unsupported(
            contract,
            "fact packet lacks body_count or topology_summary",
            "fact_packet_body_connectivity_v1",
        )
    solid_count = topology.get("solid_count")
    valid = topology.get("is_valid")
    if not _positive_integer(solid_count) or not isinstance(valid, bool):
        return unsupported(
            contract,
            "topology_summary lacks solid_count or deterministic validity",
            "fact_packet_body_connectivity_v1",
        )
    connected = body_count == 1 and solid_count == 1 and valid
    return evaluate_boolean_requirement(
        contract,
        evidence,
        connected,
        {
            "body_count": body_count,
            "solid_count": solid_count,
            "ordinary_brep_valid": valid,
            "single_connected_body": connected,
        },
        "fact_packet_body_connectivity_v1",
        limitations=(
            "This uses fact-packet body and solid counts; it does not prove assembly connectivity.",
        ),
    )


def _positive_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1
