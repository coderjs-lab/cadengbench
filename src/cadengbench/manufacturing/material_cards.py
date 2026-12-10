"""Validation for reusable material, tolerance, and finish catalog records."""

from __future__ import annotations

import math
from typing import Any, Mapping

from .evidence import EvidenceError, EvidenceRegistry


class CatalogValidationError(ValueError):
    """Raised when a catalog record cannot support evidence-safe use."""


MATERIAL_FAMILIES = frozenset(
    {"metal", "polymer", "ceramic", "timber", "composite", "other"}
)


def validate_material_cards(
    cards: list[Mapping[str, Any]], evidence: EvidenceRegistry
) -> dict[str, dict[str, Any]]:
    return _index_records(cards, "material_id", lambda card: validate_material_card(card, evidence))


def validate_material_card(card: Mapping[str, Any], evidence: EvidenceRegistry) -> dict[str, Any]:
    record = _mapping_copy(card, "material card")
    material_id = _required_string(record, "material_id")
    family = record.get("family")
    if family not in MATERIAL_FAMILIES:
        raise CatalogValidationError(f"{material_id}: unsupported material family {family!r}")
    scoring_status = record.get("scoring_status", "context_only")
    if scoring_status not in {"context_only", "eligible", "not_eligible"}:
        raise CatalogValidationError(f"{material_id}: invalid scoring_status")
    if scoring_status == "eligible":
        if not _nonempty_string(record.get("grade")):
            raise CatalogValidationError(f"{material_id}: eligible material requires an exact grade")
        if not _nonempty_string(record.get("condition_or_temper")):
            raise CatalogValidationError(
                f"{material_id}: eligible material requires condition_or_temper"
            )
    _validate_evidence_ref(record.get("governing_specification_evidence_ref"), evidence, material_id)
    properties = record.get("properties", [])
    if not isinstance(properties, list):
        raise CatalogValidationError(f"{material_id}: properties must be a list")
    for property_record in properties:
        if not isinstance(property_record, Mapping):
            raise CatalogValidationError(f"{material_id}: property must be a mapping")
        _required_string(property_record, "property")
        _finite_number(property_record.get("value"), f"{material_id}: property value")
        _required_string(property_record, "unit")
        _validate_evidence_ref(property_record.get("evidence_ref"), evidence, material_id, required=True)
    provenance = record.get("provenance")
    if provenance is not None:
        _validate_evidence_ref(provenance, evidence, material_id, required=True)
    return record


def validate_tolerance_profiles(
    profiles: list[Mapping[str, Any]], evidence: EvidenceRegistry
) -> dict[str, dict[str, Any]]:
    return _index_records(
        profiles,
        "tolerance_profile_id",
        lambda profile: _validate_requirement_profile(profile, evidence, "tolerance_profile_id"),
    )


def validate_surface_finish_profiles(
    profiles: list[Mapping[str, Any]], evidence: EvidenceRegistry
) -> dict[str, dict[str, Any]]:
    return _index_records(
        profiles,
        "surface_finish_profile_id",
        lambda profile: _validate_requirement_profile(
            profile, evidence, "surface_finish_profile_id"
        ),
    )


def _validate_requirement_profile(
    profile: Mapping[str, Any], evidence: EvidenceRegistry, id_key: str
) -> dict[str, Any]:
    record = _mapping_copy(profile, id_key)
    profile_id = _required_string(record, id_key)
    requirements = record.get("requirements", [])
    if not isinstance(requirements, list) or not requirements:
        raise CatalogValidationError(f"{profile_id}: requirements must be a non-empty list")
    identifiers: set[str] = set()
    for requirement in requirements:
        if not isinstance(requirement, Mapping):
            raise CatalogValidationError(f"{profile_id}: requirement must be a mapping")
        requirement_id = _required_string(requirement, "requirement_id")
        if requirement_id in identifiers:
            raise CatalogValidationError(f"{profile_id}: duplicate requirement_id {requirement_id}")
        identifiers.add(requirement_id)
        _finite_number(requirement.get("value"), f"{profile_id}: requirement value")
        _required_string(requirement, "unit")
        _validate_evidence_ref(requirement.get("evidence_ref"), evidence, profile_id, required=True)
    return record


def _index_records(
    records: list[Mapping[str, Any]], id_key: str, validator: Any
) -> dict[str, dict[str, Any]]:
    if not isinstance(records, list):
        raise CatalogValidationError(f"{id_key} catalog must be a list")
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        validated = validator(record)
        record_id = str(validated[id_key])
        if record_id in result:
            raise CatalogValidationError(f"duplicate {id_key}: {record_id}")
        result[record_id] = validated
    return result


def _validate_evidence_ref(
    value: Any, evidence: EvidenceRegistry, context: str, required: bool = False
) -> None:
    if value is None and not required:
        return
    if value is None:
        raise CatalogValidationError(f"{context}: evidence reference is required")
    try:
        evidence.resolve(value)
    except EvidenceError as exc:
        raise CatalogValidationError(f"{context}: invalid evidence reference: {exc}") from exc


def _mapping_copy(value: Mapping[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise CatalogValidationError(f"{label} must be a mapping")
    return dict(value)


def _required_string(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not _nonempty_string(value):
        raise CatalogValidationError(f"missing non-empty {key}")
    return str(value)


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise CatalogValidationError(f"{label} must be a finite number")
    return float(value)
