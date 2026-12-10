"""Structured source-license decisions and fail-closed release gates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .canonical import (
    GovernanceError,
    require_mapping,
    require_nonempty_string,
    require_sha256,
    sha256_json,
)


SCHEMA_VERSION = "cadengbench.license-decision.v1"
RELEASE_CHANNELS = frozenset({"public", "restricted", "sealed"})
ACCESS_CONTROLS = frozenset({"public", "authenticated_authorized_researchers", "evaluator_only"})


def build_license_decision(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and seal a channel-specific license decision.

    Approval is deliberately not inferred from a license name. Each permitted channel must
    be explicitly listed and backed by immutable evidence hashes.
    """
    value = require_mapping(record, "license decision")
    required = (
        "decision_id",
        "source_id",
        "source_snapshot_content_sha256",
        "decision",
        "license_expression",
        "evidence",
        "authorized_release_channels",
        "access_control",
        "reviewer",
    )
    missing = [key for key in required if key not in value]
    if missing:
        raise GovernanceError(f"license decision is missing: {', '.join(missing)}")
    for key in ("decision_id", "source_id", "license_expression", "reviewer"):
        require_nonempty_string(value[key], key)
    require_sha256(value["source_snapshot_content_sha256"], "source_snapshot_content_sha256")
    if value["decision"] not in {"approved", "rejected", "needs_review"}:
        raise GovernanceError("decision must be approved, rejected, or needs_review")
    channels = value["authorized_release_channels"]
    if not isinstance(channels, list) or not channels or not all(
        isinstance(channel, str) and channel in RELEASE_CHANNELS for channel in channels
    ):
        raise GovernanceError("authorized_release_channels must be a non-empty valid list")
    if len(set(channels)) != len(channels):
        raise GovernanceError("authorized_release_channels must not contain duplicates")
    access_control = value["access_control"]
    if access_control not in ACCESS_CONTROLS:
        raise GovernanceError("access_control is invalid")
    if "public" in channels and access_control != "public":
        raise GovernanceError("public release requires public access_control")
    if "restricted" in channels and access_control == "public":
        raise GovernanceError("restricted release requires non-public access_control")
    if "sealed" in channels and access_control != "evaluator_only":
        raise GovernanceError("sealed release requires evaluator_only access_control")
    evidence = value["evidence"]
    if not isinstance(evidence, list) or not evidence:
        raise GovernanceError("license evidence must be a non-empty list")
    normalized_evidence = []
    for index, entry in enumerate(evidence):
        evidence_entry = require_mapping(entry, f"evidence[{index}]")
        uri = require_nonempty_string(evidence_entry.get("uri"), f"evidence[{index}].uri")
        digest = require_sha256(evidence_entry.get("sha256"), f"evidence[{index}].sha256")
        normalized_evidence.append({"uri": uri, "sha256": digest})
    body = {
        "schema_version": SCHEMA_VERSION,
        "decision_id": value["decision_id"],
        "source_id": value["source_id"],
        "source_snapshot_content_sha256": value["source_snapshot_content_sha256"],
        "decision": value["decision"],
        "license_expression": value["license_expression"],
        "evidence": sorted(normalized_evidence, key=lambda item: (item["uri"], item["sha256"])),
        "authorized_release_channels": sorted(channels),
        "access_control": access_control,
        "reviewer": value["reviewer"],
        "notes": value.get("notes", ""),
    }
    return {**body, "decision_sha256": sha256_json(body)}


def verify_license_decision(record: Mapping[str, Any]) -> dict[str, Any]:
    verified = build_license_decision(record)
    if record.get("decision_sha256") != verified["decision_sha256"]:
        raise GovernanceError("license decision hash is invalid")
    if dict(record) != verified:
        raise GovernanceError("license decision contains unrecognized or non-canonical data")
    return verified


def evaluate_release_gate(channel: str, decisions: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate a release channel without broadening any source's stated rights."""
    if channel not in RELEASE_CHANNELS:
        raise GovernanceError("unknown release channel")
    checked = [verify_license_decision(decision) for decision in decisions]
    if not checked:
        raise GovernanceError("release gate requires at least one license decision")
    failures = []
    for decision in checked:
        if decision["decision"] != "approved":
            failures.append({"source_id": decision["source_id"], "reason": "not_approved"})
        elif channel not in decision["authorized_release_channels"]:
            failures.append({"source_id": decision["source_id"], "reason": "channel_not_authorized"})
    return {
        "schema_version": "cadengbench.release-gate.v1",
        "channel": channel,
        "status": "allowed" if not failures else "rejected",
        "decision_count": len(checked),
        "failures": failures,
        "gate_sha256": sha256_json(
            {"channel": channel, "decision_sha256s": sorted(item["decision_sha256"] for item in checked)}
        ),
    }


def require_release_allowed(channel: str, decisions: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    gate = evaluate_release_gate(channel, decisions)
    if gate["status"] != "allowed":
        raise GovernanceError(f"{channel} release gate rejected: {gate['failures']}")
    return gate
