"""Validation for process-profile catalog records without CAM semantics."""

from __future__ import annotations

from typing import Any, Mapping

from .evidence import EvidenceError, EvidenceRegistry
from .material_cards import CatalogValidationError


PROCESS_FAMILIES = frozenset(
    {
        "cnc_milling",
        "cnc_turning",
        "sheet_metal",
        "laser_cutting",
        "waterjet",
        "injection_molding",
        "casting",
        "additive_fdm",
        "additive_sla",
        "unspecified",
    }
)


def validate_process_profiles(
    profiles: list[Mapping[str, Any]],
    material_cards: Mapping[str, Mapping[str, Any]],
    evidence: EvidenceRegistry,
) -> dict[str, dict[str, Any]]:
    if not isinstance(profiles, list):
        raise CatalogValidationError("process profile catalog must be a list")
    indexed: dict[str, dict[str, Any]] = {}
    for profile in profiles:
        record = validate_process_profile(profile, material_cards, evidence)
        process_id = str(record["process_profile_id"])
        if process_id in indexed:
            raise CatalogValidationError(f"duplicate process_profile_id: {process_id}")
        indexed[process_id] = record
    return indexed


def validate_process_profile(
    profile: Mapping[str, Any],
    material_cards: Mapping[str, Mapping[str, Any]],
    evidence: EvidenceRegistry,
) -> dict[str, Any]:
    if not isinstance(profile, Mapping):
        raise CatalogValidationError("process profile must be a mapping")
    record = dict(profile)
    process_id = record.get("process_profile_id", record.get("process_id"))
    if not isinstance(process_id, str) or not process_id.strip():
        raise CatalogValidationError("process profile requires process_profile_id")
    record["process_profile_id"] = process_id
    if record.get("process_family") not in PROCESS_FAMILIES:
        raise CatalogValidationError(f"{process_id}: unsupported process_family")
    if not isinstance(record.get("capability_scope"), str) or not record["capability_scope"].strip():
        raise CatalogValidationError(f"{process_id}: capability_scope is required")
    _reject_cam_fields(record, process_id)
    material_refs = record.get("supported_material_cards", record.get("material_card_refs", []))
    if not isinstance(material_refs, list):
        raise CatalogValidationError(f"{process_id}: material card references must be a list")
    for material_id in material_refs:
        if material_id not in material_cards:
            raise CatalogValidationError(f"{process_id}: unknown material card {material_id!r}")
    evidence_refs = record.get("evidence_records", [])
    if not isinstance(evidence_refs, list):
        raise CatalogValidationError(f"{process_id}: evidence_records must be a list")
    for reference in evidence_refs:
        try:
            evidence.resolve(reference)
        except EvidenceError as exc:
            raise CatalogValidationError(f"{process_id}: invalid evidence record: {exc}") from exc
    checks = record.get("dfm_check_catalog", [])
    if not isinstance(checks, list):
        raise CatalogValidationError(f"{process_id}: dfm_check_catalog must be a list")
    check_ids: set[str] = set()
    for check in checks:
        if not isinstance(check, Mapping):
            raise CatalogValidationError(f"{process_id}: DFM check must be a mapping")
        check_id = check.get("check_id")
        if not isinstance(check_id, str) or not check_id.strip():
            raise CatalogValidationError(f"{process_id}: DFM check needs check_id")
        if check_id in check_ids:
            raise CatalogValidationError(f"{process_id}: duplicate DFM check {check_id}")
        check_ids.add(check_id)
    return record


def _reject_cam_fields(record: Mapping[str, Any], process_id: str) -> None:
    forbidden = {
        "cam_process_plan",
        "tool_library",
        "toolpath",
        "gcode",
        "machine_simulation",
        "fixture_simulation",
    }
    present = sorted(key for key in forbidden if key in record and record[key] is not None)
    if present:
        raise CatalogValidationError(
            f"{process_id}: CAM fields are outside the manufacturing catalog scope: {present}"
        )
