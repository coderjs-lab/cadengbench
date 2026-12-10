"""Scenario validation that prevents benchmark assignments becoming source claims."""

from __future__ import annotations

from typing import Any, Mapping

from .evidence import EvidenceError, EvidenceRegistry
from .material_cards import CatalogValidationError


SCENARIO_ORIGINS = frozenset({"source_explicit", "benchmark_assigned"})


def validate_source_manufacturing_evidence(
    source_evidence: Mapping[str, Any], evidence: EvidenceRegistry
) -> dict[str, Any]:
    if not isinstance(source_evidence, Mapping):
        raise CatalogValidationError("source_manufacturing_evidence must be a mapping")
    record = dict(source_evidence)
    for key in ("material", "manufacturing_process", "standards", "pmi", "tolerances", "surface_finish"):
        value = record.get(key)
        if value is None:
            continue
        values = value if isinstance(value, list) else [value]
        for claim in values:
            if not isinstance(claim, Mapping):
                raise CatalogValidationError(f"source evidence {key} entries must be mappings")
            if claim.get("source_status") != "source_explicit":
                raise CatalogValidationError(
                    f"source evidence {key} must be source_explicit; inference is prohibited"
                )
            reference = claim.get("evidence_ref")
            if reference is None:
                raise CatalogValidationError(f"source evidence {key} requires evidence_ref")
            try:
                if evidence.kind_of(reference) != "source_artifact":
                    raise CatalogValidationError(
                        f"source evidence {key} must resolve to source_artifact evidence"
                    )
                evidence.resolve(reference)
            except EvidenceError as exc:
                raise CatalogValidationError(f"source evidence {key}: {exc}") from exc
    return record


def validate_scenarios(
    scenarios: list[Mapping[str, Any]],
    material_cards: Mapping[str, Mapping[str, Any]],
    process_profiles: Mapping[str, Mapping[str, Any]],
    tolerance_profiles: Mapping[str, Mapping[str, Any]],
    finish_profiles: Mapping[str, Mapping[str, Any]],
    evidence: EvidenceRegistry,
) -> dict[str, dict[str, Any]]:
    if not isinstance(scenarios, list):
        raise CatalogValidationError("scenario catalog must be a list")
    indexed: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        record = validate_scenario(
            scenario,
            material_cards,
            process_profiles,
            tolerance_profiles,
            finish_profiles,
            evidence,
        )
        scenario_id = str(record["scenario_id"])
        if scenario_id in indexed:
            raise CatalogValidationError(f"duplicate scenario_id: {scenario_id}")
        indexed[scenario_id] = record
    return indexed


def validate_scenario(
    scenario: Mapping[str, Any],
    material_cards: Mapping[str, Mapping[str, Any]],
    process_profiles: Mapping[str, Mapping[str, Any]],
    tolerance_profiles: Mapping[str, Mapping[str, Any]],
    finish_profiles: Mapping[str, Mapping[str, Any]],
    evidence: EvidenceRegistry,
) -> dict[str, Any]:
    if not isinstance(scenario, Mapping):
        raise CatalogValidationError("scenario must be a mapping")
    record = dict(scenario)
    scenario_id = record.get("scenario_id")
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise CatalogValidationError("scenario_id is required")
    origin = record.get("origin")
    if origin not in SCENARIO_ORIGINS:
        raise CatalogValidationError(f"{scenario_id}: invalid scenario origin")
    _validate_catalog_ref(record, "material_card_ref", material_cards, scenario_id)
    _validate_catalog_ref(record, "process_profile_ref", process_profiles, scenario_id, required=True)
    _validate_catalog_ref(record, "tolerance_profile_ref", tolerance_profiles, scenario_id)
    _validate_catalog_ref(record, "surface_finish_profile_ref", finish_profiles, scenario_id)
    checks = record.get("applicable_dfm_checks", [])
    if not isinstance(checks, list) or len(checks) != len(set(checks)):
        raise CatalogValidationError(f"{scenario_id}: applicable_dfm_checks must have unique IDs")
    if origin == "benchmark_assigned":
        if record.get("claims_source_intent", False) is not False:
            raise CatalogValidationError(
                f"{scenario_id}: benchmark-assigned scenario cannot claim source intent"
            )
        if not isinstance(record.get("requirement_text"), str) or not record["requirement_text"].strip():
            raise CatalogValidationError(f"{scenario_id}: benchmark scenario needs requirement_text")
        reference = record.get("assignment_evidence_ref")
        if reference is None:
            raise CatalogValidationError(
                f"{scenario_id}: benchmark scenario needs assignment_evidence_ref"
            )
        try:
            if evidence.kind_of(reference) != "benchmark_requirement":
                raise CatalogValidationError(
                    f"{scenario_id}: assignment evidence must be benchmark_requirement"
                )
            evidence.resolve(reference)
        except EvidenceError as exc:
            raise CatalogValidationError(f"{scenario_id}: invalid assignment evidence: {exc}") from exc
    else:
        if record.get("claims_source_intent") is not True:
            raise CatalogValidationError(
                f"{scenario_id}: source-explicit scenario must explicitly preserve source evidence"
            )
        reference = record.get("assignment_evidence_ref")
        if reference is None:
            raise CatalogValidationError(f"{scenario_id}: source scenario needs assignment_evidence_ref")
        try:
            if evidence.kind_of(reference) != "source_artifact":
                raise CatalogValidationError(
                    f"{scenario_id}: source assignment must cite source_artifact evidence"
                )
            evidence.resolve(reference)
        except EvidenceError as exc:
            raise CatalogValidationError(f"{scenario_id}: invalid source assignment evidence: {exc}") from exc
    return record


def _validate_catalog_ref(
    record: Mapping[str, Any],
    key: str,
    catalog: Mapping[str, Mapping[str, Any]],
    scenario_id: str,
    required: bool = False,
) -> None:
    value = record.get(key)
    if value is None and not required:
        return
    if not isinstance(value, str) or value not in catalog:
        raise CatalogValidationError(f"{scenario_id}: unknown {key} {value!r}")
