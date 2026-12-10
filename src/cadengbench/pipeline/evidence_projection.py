"""Bounded, source-linked evidence projections for production annotation roles."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from .io import canonical_json_bytes, sha256_json


def _block_value(annotation: Mapping[str, Any], key: str) -> Any:
    block = annotation.get(key)
    if not isinstance(block, Mapping):
        return None
    return block.get("value")


def _records_with_ids(
    records: Sequence[Any],
    identifiers: set[str],
    *,
    id_keys: Sequence[str],
    limit: int,
) -> tuple[list[dict[str, Any]], int]:
    mappings = [dict(value) for value in records if isinstance(value, Mapping)]
    selected = []
    remaining = []
    for record in mappings:
        serialized = sha256_json(record)
        direct = any(
            isinstance(record.get(key), str) and record[key] in identifiers
            for key in id_keys
        )
        referenced = any(identifier in str(record) for identifier in identifiers)
        (selected if direct or referenced else remaining).append((serialized, record))
    selected.sort(key=lambda value: value[0])
    remaining.sort(key=lambda value: value[0])
    ordered = [record for _, record in (*selected, *remaining)]
    return ordered[:limit], max(0, len(ordered) - limit)


def _bounded_identifier_values(values: Any, *, limit: int = 8) -> dict[str, Any]:
    records = [value for value in (values or []) if isinstance(value, str)]
    result: dict[str, Any] = {
        "values": records[:limit],
        "omitted_count": max(0, len(records) - limit),
    }
    if len(records) > limit:
        result["full_values_sha256"] = sha256_json(records)
    return result


def _large_value_summary(value: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "full_value_sha256": sha256_json(value),
        "full_value_archived": True,
        "value_type": type(value).__name__,
    }
    if isinstance(value, (list, tuple, Mapping)):
        result["record_count"] = len(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        statuses = Counter(
            str(record.get("status"))
            for record in value
            if isinstance(record, Mapping) and record.get("status") is not None
        )
        if statuses:
            result["status_counts"] = dict(sorted(statuses.items()))
    return result


def _compact_history_value(value: Any, *, byte_limit: int = 4096) -> Any:
    if len(canonical_json_bytes(value)) <= byte_limit:
        return value
    if isinstance(value, Mapping):
        compact = {}
        for key, child in value.items():
            compact[key] = (
                child
                if len(canonical_json_bytes(child)) <= byte_limit // 2
                else _large_value_summary(child)
            )
        compact["full_value_sha256"] = sha256_json(value)
        compact["full_value_archived"] = True
        return (
            compact
            if len(canonical_json_bytes(compact)) <= byte_limit * 2
            else _large_value_summary(value)
        )
    return _large_value_summary(value)


def _compact_text(value: Any, *, character_limit: int) -> Any:
    """Retain a readable excerpt of oversized source prose with provenance."""

    if not isinstance(value, str) or len(value) <= character_limit:
        return value
    return {
        "excerpt": value[:character_limit],
        "full_value_sha256": sha256_json(value),
        "full_value_archived": True,
        "omitted_character_count": len(value) - character_limit,
    }


def _compact_parameter_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Keep stable parametric bindings without source-side diagnostics."""

    compact = {
        key: record.get(key)
        for key in (
            "parameter_id",
            "semantic_name",
            "base_value",
            "canonical_value",
            "unit",
            "canonical_unit",
            "editable",
            "binding_kind",
            "feature_ref",
            "source_pointer",
            "authority",
            "occ_replay_binding_id",
            "occ_replay_qualified_candidate",
        )
        if key in record
    }
    for key in (
        "relation_ids",
        "source_operation_refs",
        "allowed_values",
        "constraints",
    ):
        if key in record:
            compact[key] = _compact_history_value(record[key], byte_limit=1024)
    return compact


def _compact_operation_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Project only operation identity and source-location facts."""

    compact = {
        key: record.get(key)
        for key in (
            "operation_id",
            "operation_type",
            "name",
            "feature_id",
            "source_pointer",
            "timeline_index",
            "authority",
            "status",
        )
        if key in record
    }
    for key in ("source_parameter_refs", "parameter_ids", "entity_refs"):
        if key in record:
            compact[key] = _bounded_identifier_values(record[key], limit=8)
    return compact


def _compact_relation_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Project a constraint relation without replay or solver payloads."""

    compact = {
        key: record.get(key)
        for key in (
            "relation_id",
            "relation_type",
            "expression",
            "formula",
            "hard",
            "z3_encodable",
            "source_pointer",
            "authority",
            "status",
        )
        if key in record
    }
    for key in ("entity_refs", "parameter_ids", "source_parameter_refs"):
        if key in record:
            compact[key] = _bounded_identifier_values(record[key], limit=8)
    return compact


def _compact_probe_measurement(value: Any) -> dict[str, Any]:
    """Keep a replay probe's measurable result, not its bulky execution trace."""

    if not isinstance(value, Mapping):
        return _large_value_summary(value)
    return {
        key: value.get(key)
        for key in (
            "measurement_name",
            "measurement_status",
            "method",
            "authority",
            "unit",
            "expected_value",
            "measured_value",
            "absolute_error",
            "absolute_tolerance",
            "expected_entity_count",
            "observed_entity_count",
            "value_origin",
            "tolerance_agreement",
        )
        if key in value
    } | {
        "full_measurement_sha256": sha256_json(value),
        "full_measurement_archived": True,
    }


def _compact_feasible_probe(value: Any) -> dict[str, Any]:
    """Project one replay probe into a small, source-linked range observation."""

    if not isinstance(value, Mapping):
        return _large_value_summary(value)
    geometry = value.get("geometry_delta")
    integrity = value.get("non_target_integrity_evidence")
    compact: dict[str, Any] = {
        key: value.get(key)
        for key in (
            "execution_status",
            "edit_replay_contract",
            "evidence_class",
            "native_fusion_execution_used",
            "reconstruction_contract",
            "replay_origin",
        )
        if key in value
    }
    assigned = value.get("assigned_values")
    if isinstance(assigned, Mapping):
        compact["assigned_values"] = {
            str(key): assigned[key] for key in sorted(assigned, key=str)[:6]
        }
        if len(assigned) > 6:
            compact["assigned_values_omitted_count"] = len(assigned) - 6
            compact["assigned_values_sha256"] = sha256_json(assigned)
    if isinstance(geometry, Mapping):
        compact["geometry_delta"] = {
            key: geometry.get(key)
            for key in (
                "solid_count_delta",
                "face_count_delta",
                "edge_count_delta",
                "volume_delta",
                "volume_delta_fraction",
            )
            if key in geometry
        }
    if "named_target_measurement" in value:
        compact["named_target_measurement"] = _compact_probe_measurement(
            value["named_target_measurement"]
        )
    if isinstance(integrity, Mapping):
        compact["non_target_integrity"] = {
            key: integrity.get(key)
            for key in (
                "method",
                "non_target_source_unchanged",
            )
            if key in integrity
        }
    compact["full_probe_sha256"] = sha256_json(value)
    compact["full_probe_archived"] = True
    return compact


def _compact_valid_parameter_space(value: Any) -> dict[str, Any]:
    """Expose the verified edit envelope without serializing replay artifacts.

    Fusion qualification records contain full STEP paths, reconstruction reports,
    operation traces, and source assignment diagnostics for each probe. Those are
    necessary archived evidence, but they are not useful model context and were the
    dominant cause of oversized annotation inputs.
    """

    if not isinstance(value, Mapping):
        return {
            "availability": "not_available",
            "full_value_sha256": sha256_json(value),
            "full_value_archived": True,
        }
    raw_samples = value.get("verified_target_feasible_samples")
    samples = (
        list(raw_samples)
        if isinstance(raw_samples, Sequence)
        and not isinstance(raw_samples, (str, bytes, bytearray))
        else []
    )
    compact_samples = [
        _compact_feasible_probe(sample)
        for sample in samples[:1]
        if isinstance(sample, Mapping)
    ]
    result: dict[str, Any] = {
        "availability": "verified_target_samples_only",
        "sampled_envelope": _compact_history_value(
            value.get("sampled_envelope") or {}, byte_limit=2048
        ),
        "verified_target_feasible_samples": compact_samples,
        "verified_target_feasible_sample_count": len(samples),
        "omitted_verified_target_feasible_sample_count": max(
            0, len(samples) - len(compact_samples)
        ),
        "infeasible_region_count": len(value.get("infeasible_regions") or []),
        "invalid_region_test_count": len(value.get("invalid_region_tests") or []),
        "full_value_sha256": sha256_json(value),
        "full_value_archived": True,
    }
    warning = value.get("warning")
    if isinstance(warning, str) and warning:
        result["warning"] = warning[:600]
    return result


def _compact_edit_contract_seed(edits: Mapping[str, Any]) -> dict[str, Any]:
    """Return the small edit facts needed by annotation roles.

    This is deliberately a projection rather than a truncation: all omitted
    replay evidence remains in the item artifact and is bound by its hash.
    """

    result: dict[str, Any] = {}
    for key in ("task_style", "status", "oracle_authority"):
        if key in edits:
            result[key] = edits.get(key)
    if "intent_description_candidate" in edits:
        result["intent_description_candidate"] = _compact_text(
            edits.get("intent_description_candidate"), character_limit=1200
        )
    for key in (
        "expected_geometry_effects",
        "non_target_preservation",
        "validation_oracle_data",
    ):
        if key in edits:
            result[key] = _compact_history_value(edits.get(key), byte_limit=2048)
    if "valid_parameter_space" in edits:
        result["valid_parameter_space"] = _compact_valid_parameter_space(
            edits["valid_parameter_space"]
        )
    return result


def _compact_feature_record(record: Mapping[str, Any]) -> dict[str, Any]:
    compact = {
        key: record.get(key)
        for key in (
            "feature_id",
            "feature_type",
            "evidence_status",
        )
        if key in record
    }
    for key in ("source_operation_refs", "source_parameter_refs", "visible_in_views"):
        if key in record:
            bounded = _bounded_identifier_values(record.get(key), limit=3)
            compact[key] = bounded.pop("values")
            compact[f"{key}_omitted_count"] = bounded.pop("omitted_count")
            if bounded:
                compact[f"{key}_full_sha256"] = bounded["full_values_sha256"]
    for key in ("face_ids", "edge_ids"):
        if key not in record:
            continue
        bounded = _bounded_identifier_values(record.get(key), limit=8)
        compact[key] = bounded.pop("values")
        compact[f"{key}_omitted_count"] = bounded.pop("omitted_count")
        if bounded:
            compact[f"{key}_full_sha256"] = bounded["full_values_sha256"]
    signature = record.get("geometry_signature")
    if isinstance(signature, Mapping):
        canonical_faces = signature.get("canonical_faces") or []
        compact["geometry_signature"] = {
            key: signature.get(key)
            for key in ("aggregate_signature_hash", "signature_version")
            if key in signature
        } | {
            "canonical_face_count": len(canonical_faces),
            "canonical_faces_sha256": sha256_json(canonical_faces),
            "full_geometry_signature_archived": True,
        }
    elif signature is not None:
        compact["geometry_signature"] = _large_value_summary(signature)
    lineage = record.get("lineage_evidence")
    if lineage:
        compact["lineage_evidence_summary"] = _large_value_summary(lineage)
    return compact


def _compact_hole_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: record.get(key)
        for key in (
            "authority",
            "axis_direction",
            "circular_edge_count",
            "classification",
            "depth",
            "depth_to_diameter",
            "diameter",
            "face_id",
            "feature_id",
            "internal",
            "near_full_cylinder",
        )
        if key in record
    }


def _source_authority(annotation: Mapping[str, Any]) -> dict[str, Any]:
    source = annotation["source_identity"]
    keys = (
        "source_key",
        "source_dataset",
        "source_record_id",
        "source_snapshot",
        "source_license",
        "redistribution_status",
        "oracle_authority",
        "native_history_authority",
        "canonical_geometry_authority",
        "source_notes",
    )
    result = {key: source[key] for key in keys if key in source}
    if "source_notes" in result:
        result["source_notes"] = _compact_history_value(
            result["source_notes"], byte_limit=2048
        )
    return result


def _edit_oracle_summary(annotation: Mapping[str, Any]) -> dict[str, Any]:
    """Expose edit bindings to annotators without exposing hidden CAD references."""

    oracle = _block_value(annotation, "edit_target_oracle")
    if not isinstance(oracle, Mapping):
        return {"availability": "not_available"}
    parameter = oracle.get("parameter_contract") or {}
    geometry = oracle.get("geometry_contract") or {}
    preservation = oracle.get("preservation_contract") or {}
    qualification = oracle.get("qualification") or {}
    parameter_contract = {
        key: parameter.get(key)
        for key in (
            "parameter_key",
            "parameter_id",
            "feature_id",
            "source_pointer",
            "source_unit",
            "canonical_unit",
            "scale_to_canonical",
            "base_value",
            "target_value",
            "measurement",
        )
        if key in parameter
    }
    probe_values = parameter.get("verified_probe_values")
    if isinstance(probe_values, Sequence) and not isinstance(
        probe_values, (str, bytes, bytearray)
    ):
        parameter_contract["verified_probe_values"] = list(probe_values)[:8]
        if len(probe_values) > 8:
            parameter_contract["verified_probe_values_omitted_count"] = (
                len(probe_values) - 8
            )
            parameter_contract["verified_probe_values_sha256"] = sha256_json(
                probe_values
            )
    if "measurement" in parameter:
        parameter_contract["measurement"] = _compact_probe_measurement(
            parameter["measurement"]
        )
    raw_limitations = oracle.get("limitations")
    limitations = (
        list(raw_limitations)
        if isinstance(raw_limitations, Sequence)
        and not isinstance(raw_limitations, (str, bytes, bytearray))
        else []
    )
    return {
        "availability": "available",
        "oracle_id": oracle.get("oracle_id"),
        "status": oracle.get("status"),
        "source_key": oracle.get("source_key"),
        "authority_boundary": _compact_history_value(
            oracle.get("authority_boundary"), byte_limit=1024
        ),
        "parameter_contract": parameter_contract,
        "geometry_contract": {
            key: geometry.get(key)
            for key in (
                "valid_solid_required",
                "solid_count_preserved",
                "geometry_change_required",
                "comparison_protocol",
                "topology_partition_policy",
            )
            if key in geometry
        },
        "preservation_contract": {
            "non_target_source_unchanged": preservation.get(
                "non_target_source_unchanged"
            ),
            "integrity_method": preservation.get("integrity_method"),
        },
        "qualification": {
            key: qualification.get(key)
            for key in (
                "all_probe_replays_verified",
                "target_replay_verified",
                "nominal_source_equivalence_required",
                "nominal_source_equivalence_verified",
                "evaluator_uses_llm_judge",
            )
            if key in qualification
        },
        "limitations": [
            _compact_text(value, character_limit=600) for value in limitations[:6]
        ],
        "limitations_omitted_count": max(0, len(limitations) - 6),
        "limitations_sha256": sha256_json(limitations),
        "hidden_reference_artifacts_withheld": True,
    }


def _target_context(annotation: Mapping[str, Any]) -> dict[str, Any]:
    facts = _block_value(annotation, "deterministic_fact_packet") or {}
    grounding = _block_value(annotation, "feature_grounding") or {}
    edits = _block_value(annotation, "parametric_edit_annotations") or {}
    target_parameter_ids = set(edits.get("target_parameter_ids") or [])
    target_feature_ids = set(edits.get("target_feature_ids") or [])
    parameter_system = edits.get("parameter_system") or {}
    for binding in parameter_system.get("target_bindings") or []:
        if isinstance(binding, Mapping) and isinstance(
            binding.get("parameter_id"), str
        ):
            target_parameter_ids.add(binding["parameter_id"])
    preservation = edits.get("non_target_preservation") or {}
    preserved_parameter_ids = set(preservation.get("preserved_parameters") or [])
    preserved_feature_ids = set(preservation.get("preserved_feature_ids") or [])
    relevant_ids = (
        target_parameter_ids
        | target_feature_ids
        | preserved_parameter_ids
        | preserved_feature_ids
    )
    parameters, omitted_parameters = _records_with_ids(
        facts.get("parameter_table") or [],
        relevant_ids,
        id_keys=("parameter_id",),
        limit=4,
    )
    for feature in grounding.get("features") or []:
        if not isinstance(feature, Mapping):
            continue
        refs = set(feature.get("source_parameter_refs") or [])
        if refs & target_parameter_ids and isinstance(feature.get("feature_id"), str):
            target_feature_ids.add(feature["feature_id"])
    relevant_ids |= target_feature_ids
    features, omitted_features = _records_with_ids(
        grounding.get("features") or [],
        relevant_ids,
        id_keys=("feature_id",),
        limit=4,
    )
    operations, omitted_operations = _records_with_ids(
        facts.get("operation_sequence") or [],
        relevant_ids,
        id_keys=("operation_id",),
        limit=4,
    )
    relations, omitted_relations = _records_with_ids(
        facts.get("constraint_relations") or [],
        relevant_ids,
        id_keys=("relation_id",),
        limit=2,
    )
    hole_inventory = facts.get("hole_and_cavity_inventory") or {}
    holes = [
        _compact_hole_record(value)
        for value in hole_inventory.get("holes") or []
        if isinstance(value, Mapping)
    ]
    inventory_summary = {
        key: hole_inventory.get(key)
        for key in ("hole_count", "method")
        if key in hole_inventory
    }
    if "limitations" in hole_inventory:
        inventory_summary["limitations"] = _compact_history_value(
            hole_inventory.get("limitations"), byte_limit=1024
        )
    assessments = hole_inventory.get("all_cylindrical_face_assessments") or []
    if assessments:
        inventory_summary["all_cylindrical_face_assessments_summary"] = (
            _large_value_summary(assessments)
        )
    measurements = {
        "units": facts.get("units"),
        "body_count": facts.get("body_count"),
        "bbox": _compact_history_value(facts.get("bbox"), byte_limit=1024),
        "volume": facts.get("volume"),
        "surface_area": facts.get("surface_area"),
        "center_of_mass_geometry_only": facts.get("center_of_mass_geometry_only"),
        "topology_summary": _compact_history_value(
            facts.get("topology_summary"), byte_limit=2048
        ),
        "hole_and_cavity_inventory": inventory_summary
        | {"holes": holes[:4], "omitted_hole_records": max(0, len(holes) - 4)},
        "target_parameters": [
            _compact_parameter_record(value)
            for value in parameters
            if value.get("parameter_id") in target_parameter_ids
        ],
    }
    return {
        "target_parameter_ids": sorted(target_parameter_ids),
        "target_feature_ids": sorted(target_feature_ids),
        "preserved_parameter_ids": sorted(preserved_parameter_ids),
        "preserved_feature_ids": sorted(preserved_feature_ids),
        "parameters": [_compact_parameter_record(value) for value in parameters],
        "features": [_compact_feature_record(value) for value in features],
        "operations": [_compact_operation_record(value) for value in operations],
        "constraint_relations": [
            _compact_relation_record(value) for value in relations
        ],
        "measurements": measurements,
        "edit_contract_seed": _compact_edit_contract_seed(edits),
        "edit_target_oracle": _edit_oracle_summary(annotation),
        "omitted_counts": {
            "parameters": omitted_parameters,
            "features": omitted_features,
            "operations": omitted_operations,
            "constraint_relations": omitted_relations,
        },
    }


def compact_manufacturing_context(annotation: Mapping[str, Any]) -> dict[str, Any]:
    value = _block_value(annotation, "material_process_annotations") or {}
    result = {
        key: _compact_history_value(value.get(key), byte_limit=2048)
        for key in (
            "material_card",
            "process_profile",
            "material_process_scenario",
            "source_manufacturing_evidence",
            "standards_tolerance_finish_context",
            "annotation_boundary",
        )
        if key in value
    }
    summaries = []
    for measurement in value.get("deterministic_dfm_measurements") or []:
        if not isinstance(measurement, Mapping):
            continue
        summaries.append(
            {
                key: measurement.get(key)
                for key in (
                    "measurement_id",
                    "check_family",
                    "measurement_kind",
                    "minimum_candidate_mm",
                    "hole_count",
                    "minimum_diameter_mm",
                    "maximum_depth_to_diameter",
                    "threshold",
                    "diameter_threshold",
                    "depth_ratio_threshold",
                    "compliance_verdict",
                    "authority",
                    "limitations",
                )
                if key in measurement
            }
        )
    result["deterministic_dfm_measurement_summaries"] = summaries[:12]
    result["deterministic_dfm_measurement_count"] = len(summaries)
    result["deterministic_dfm_measurement_omitted_count"] = max(0, len(summaries) - 12)
    if len(summaries) > 12:
        result["deterministic_dfm_measurements_sha256"] = sha256_json(summaries)
    return result


def _projection_manifest(
    annotation: Mapping[str, Any], target: Mapping[str, Any], role: str
) -> dict[str, Any]:
    source_blocks = (
        "source_identity",
        "deterministic_fact_packet",
        "feature_grounding",
        "parametric_edit_annotations",
        "material_process_annotations",
        "engineering_scenario",
        "edit_target_oracle",
    )
    return {
        "profile_id": "cadengbench-p.functional-edit-target-local.v2",
        "role_id": role,
        "projection_is_source_evidence_summary": False,
        "full_source_packet_remains_archived": True,
        "source_block_hashes": {
            key: sha256_json(annotation[key])
            for key in source_blocks
            if key in annotation
        },
        "omitted_record_counts": target["omitted_counts"],
        "rules": {
            "source_ids_are_copied_not_summarized": "deterministic_projection",
            "units_and_authority_are_preserved": "deterministic_projection",
            "publication_requires_postchecks": "deterministic_pipeline",
            "llm_judge_allowed": False,
        },
    }


def _compact_source_history(source_history: Mapping[str, Any]) -> dict[str, Any]:
    """Keep construction semantics, not per-face or source-application payloads."""

    result: dict[str, Any] = {}
    if "history_kind" in source_history:
        result["history_kind"] = source_history.get("history_kind")
    raw_limitations = source_history.get("history_limitations")
    if isinstance(raw_limitations, Sequence) and not isinstance(
        raw_limitations, (str, bytes, bytearray)
    ):
        result["history_limitations"] = [
            _compact_text(value, character_limit=400) for value in raw_limitations[:4]
        ]
        result["history_limitations_omitted_count"] = max(0, len(raw_limitations) - 4)
        if len(raw_limitations) > 4:
            result["history_limitations_sha256"] = sha256_json(raw_limitations)
    lineage = source_history.get("fusion_face_lineage")
    if isinstance(lineage, Mapping):
        result["fusion_face_lineage"] = {
            "coverage": _compact_history_value(
                lineage.get("coverage"), byte_limit=1024
            ),
            "full_value_sha256": sha256_json(lineage),
            "full_value_archived": True,
        }
    source_properties = source_history.get("source_properties")
    if isinstance(source_properties, Mapping):
        result["source_properties"] = {
            key: _compact_history_value(source_properties.get(key), byte_limit=512)
            for key in ("area", "volume", "body_count", "bounding_box")
            if key in source_properties
        } | {
            "full_value_sha256": sha256_json(source_properties),
            "full_value_archived": True,
        }
    known = {
        "history_kind",
        "history_limitations",
        "fusion_face_lineage",
        "source_properties",
    }
    unknown = {key: value for key, value in source_history.items() if key not in known}
    if unknown:
        result["other_history_fields"] = _large_value_summary(unknown)
    result["full_source_history_sha256"] = sha256_json(source_history)
    result["full_source_history_archived"] = True
    return result


_UPSTREAM_PAYLOAD_PRIORITY = (
    "scenario_id",
    "analysis_id",
    "binding_plan_id",
    "candidate_id",
    "audit_id",
    "candidate_instruction",
    "requested_changes",
    "target_bindings",
    "preservation_bindings",
    "deterministic_acceptance",
    "measurable_effects",
    "unresolved_risks",
    "operating_conditions",
    "engineering_requirement",
    "functional_interface",
    "application_context",
    "causal_chain",
    "limitations",
    "findings",
)

_UPSTREAM_IDENTITY_FIELDS = frozenset(
    {
        "scenario_id",
        "analysis_id",
        "binding_plan_id",
        "candidate_id",
        "audit_id",
        "audited_candidate_id",
    }
)


def _upstream_payload_identity_projection(value: Any) -> dict[str, Any]:
    """Retain downstream join keys at their original payload paths."""

    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key, child in value.items():
        key_text = str(key)
        if key_text in _UPSTREAM_IDENTITY_FIELDS and isinstance(
            child, (str, int, float)
        ):
            result[key_text] = child
            continue
        nested = _upstream_payload_identity_projection(child)
        if nested:
            result[key_text] = nested
    return result


def _compact_candidate_value(
    value: Any,
    *,
    depth: int = 0,
    max_string_characters: int = 600,
    max_mapping_keys: int = 12,
    max_list_items: int = 4,
) -> Any:
    """Make a model-candidate handoff compact while retaining usable content.

    Candidate outputs are non-authoritative annotation intermediates. When one
    is abnormally large, downstream roles receive a labeled excerpt instead of
    forcing a later wave to fail on a byte limit. The immutable candidate file
    remains the complete source of record and its hash is carried separately.
    """

    if isinstance(value, str):
        return _compact_text(value, character_limit=max_string_characters)
    if isinstance(value, Mapping):
        priority = [key for key in _UPSTREAM_PAYLOAD_PRIORITY if key in value]
        remaining = sorted(
            (key for key in value if key not in priority), key=lambda key: str(key)
        )
        keys = (priority + remaining)[:max_mapping_keys]
        compact = {
            str(key): _compact_candidate_value(
                value[key],
                depth=depth + 1,
                max_string_characters=max(160, max_string_characters // 2),
                max_mapping_keys=max(4, max_mapping_keys - 2),
                max_list_items=max(2, max_list_items - 1),
            )
            for key in keys
        }
        if len(value) > len(keys):
            compact["_projection_omitted_key_count"] = len(value) - len(keys)
        return compact
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _compact_candidate_value(
                child,
                depth=depth + 1,
                max_string_characters=max(160, max_string_characters // 2),
                max_mapping_keys=max(4, max_mapping_keys - 2),
                max_list_items=max(2, max_list_items - 1),
            )
            for child in list(value)[:max_list_items]
        ]
    return value


def _compact_upstream_output(
    output: Mapping[str, Any], *, byte_limit: int
) -> dict[str, Any]:
    if len(canonical_json_bytes(output)) <= byte_limit:
        return dict(output)
    identity_keys = (
        "schema_version",
        "protocol_version",
        "bundle_id",
        "item_id",
        "role_id",
        "prompt_id",
        "prompt_version",
        "record_authority",
        "output_status",
    )
    result = {key: output[key] for key in identity_keys if key in output}
    payload = output.get("payload")
    if payload is not None:
        result["payload"] = _compact_candidate_value(payload)
    for key in ("abstentions", "escalation", "self_check"):
        if key in output:
            result[key] = _compact_candidate_value(
                output[key],
                max_string_characters=320,
                max_mapping_keys=8,
                max_list_items=3,
            )
    result["upstream_output_projection"] = {
        "full_output_sha256": sha256_json(output),
        "full_output_archived": True,
        "representation": "deterministic_compact_candidate_handoff_v1",
    }
    if len(canonical_json_bytes(result)) <= byte_limit:
        return result
    payload_summary = _large_value_summary(payload)
    payload_identity = _upstream_payload_identity_projection(payload)
    result["payload"] = payload_identity or payload_summary
    if payload_identity:
        result["upstream_output_projection"]["payload_summary"] = payload_summary
    for key in ("abstentions", "escalation", "self_check"):
        result.pop(key, None)
    return result


def _apply_projection_budget(
    projection: Mapping[str, Any], *, role: str, byte_budget: int | None
) -> dict[str, Any]:
    """Preserve normal inputs and compact only exceptional upstream handoffs."""

    result = dict(projection)
    if byte_budget is None:
        return result
    if byte_budget < 1024:
        raise ValueError(
            f"projection byte budget is too small for {role}: {byte_budget}"
        )
    target = max(1024, int(byte_budget * 0.85))
    initial_bytes = len(canonical_json_bytes(result))
    if initial_bytes <= target:
        return result
    upstream_keys = sorted(
        key
        for key, value in result.items()
        if key.endswith("_output") and isinstance(value, Mapping)
    )
    if upstream_keys:
        base = dict(result)
        for key in upstream_keys:
            base[key] = {"upstream_output_projection": "pending_compaction"}
        available = target - len(canonical_json_bytes(base))
        per_output_limit = max(2048, available // len(upstream_keys))
        for key in upstream_keys:
            result[key] = _compact_upstream_output(
                result[key], byte_limit=per_output_limit
            )
    manifest = result.get("evidence_projection_manifest")
    if isinstance(manifest, Mapping):
        result["evidence_projection_manifest"] = {
            **manifest,
            "dynamic_budget_compaction": {
                "role": role,
                "configured_byte_budget": byte_budget,
                "target_byte_budget": target,
                "input_bytes_before": initial_bytes,
                "input_bytes_after": len(canonical_json_bytes(result)),
                "compacted_upstream_roles": upstream_keys,
            },
        }
    final_bytes = len(canonical_json_bytes(result))
    if final_bytes > byte_budget:
        raise ValueError(
            f"projected annotation input remains above budget for {role}: "
            f"{final_bytes} > {byte_budget} bytes"
        )
    return result


def _edit_binding_upstream_outputs(
    upstream: Mapping[str, Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """Expose every declared parent required to validate a binding plan."""

    return {
        "engineering_scenario_author_output": upstream["engineering_scenario_author"],
        "engineering_effect_analyst_output": upstream["engineering_effect_analyst"],
    }


def project_functional_edit_inputs(
    package: Mapping[str, Any],
    role: str,
    *,
    upstream_role_outputs: Mapping[str, Mapping[str, Any]],
    dependency_roles: Sequence[str],
    byte_budget: int | None = None,
) -> dict[str, Any]:
    """Compile one bounded role view without changing evidence authority."""

    annotation = package["multimodal_annotation_package"]
    target = _target_context(annotation)
    source_authority = _source_authority(annotation)
    source_history = (_block_value(annotation, "deterministic_fact_packet") or {}).get(
        "source_history"
    ) or {}
    if not isinstance(source_history, Mapping):
        source_history = {
            "source_history_summary": _large_value_summary(source_history)
        }
    history = {
        "source_history": _compact_source_history(source_history),
        "operations": target["operations"],
        "constraint_relations": target["constraint_relations"],
        "edit_contract_seed": target["edit_contract_seed"],
    }
    binding_catalog = {
        "target_parameter_ids": target["target_parameter_ids"],
        "target_feature_ids": target["target_feature_ids"],
        "preserved_parameter_ids": target["preserved_parameter_ids"],
        "preserved_feature_ids": target["preserved_feature_ids"],
        "parameters": target["parameters"],
        "features": target["features"],
    }
    upstream = {
        dependency: upstream_role_outputs[dependency] for dependency in dependency_roles
    }
    manifest = _projection_manifest(annotation, target, role)
    scenario_seed = _compact_history_value(
        annotation.get("engineering_scenario", {"availability": "not_provided"}),
        byte_limit=4096,
    )
    target_identity = {
        "target_feature_ids": target["target_feature_ids"],
        "target_parameter_ids": target["target_parameter_ids"],
    }
    common = {
        "source_authority_packet": source_authority,
        # The full measurement table is exposed once under available_measurements.
        # Keeping the identity packet separate avoids duplicating several KiB per
        # request while preserving every projected source fact.
        "deterministic_fact_packet": target_identity,
        "source_history_packet": history,
        "feature_parameter_binding_catalog": binding_catalog,
        "available_measurements": target["measurements"],
        "deterministic_edit_target_oracle": target["edit_target_oracle"],
        "benchmark_engineering_scenario_seed": scenario_seed,
        "material_process_context": compact_manufacturing_context(annotation),
        "evidence_projection_manifest": manifest,
    }
    if role == "engineering_scenario_author":
        return _apply_projection_budget(common, role=role, byte_budget=byte_budget)
    if role == "engineering_effect_analyst":
        return _apply_projection_budget(
            {
                "source_authority_packet": source_authority,
                "deterministic_fact_packet": common["deterministic_fact_packet"],
                "available_measurements": target["measurements"],
                "deterministic_edit_target_oracle": target["edit_target_oracle"],
                "material_process_context": common["material_process_context"],
                "engineering_scenario_author_output": upstream[
                    "engineering_scenario_author"
                ],
                "evidence_projection_manifest": manifest,
            },
            role=role,
            byte_budget=byte_budget,
        )
    if role == "edit_binding_engineer":
        return _apply_projection_budget(
            {
                "source_authority_packet": source_authority,
                "deterministic_fact_packet": common["deterministic_fact_packet"],
                "source_history_packet": history,
                "feature_parameter_binding_catalog": binding_catalog,
                "available_measurements": target["measurements"],
                "deterministic_edit_target_oracle": target["edit_target_oracle"],
                **_edit_binding_upstream_outputs(upstream),
                "evidence_projection_manifest": manifest,
            },
            role=role,
            byte_budget=byte_budget,
        )
    if role == "functional_edit_synthesizer":
        return _apply_projection_budget(
            {
                **{
                    f"{dependency}_output": value
                    for dependency, value in upstream.items()
                },
                "source_numeric_consistency_table": target["measurements"],
                "deterministic_edit_target_oracle": target["edit_target_oracle"],
                "evidence_projection_manifest": manifest,
            },
            role=role,
            byte_budget=byte_budget,
        )
    if role == "functional_edit_critic":
        return _apply_projection_budget(
            {
                "source_authority_packet": source_authority,
                "deterministic_fact_packet": {
                    **target_identity,
                    "measurements": target["measurements"],
                },
                "source_history_packet": history,
                "feature_parameter_binding_catalog": binding_catalog,
                "deterministic_edit_target_oracle": target["edit_target_oracle"],
                **{
                    f"{dependency}_output": value
                    for dependency, value in upstream.items()
                },
                "deterministic_precritic_report": {
                    "known_parameter_ids": sorted(
                        value["parameter_id"]
                        for value in target["parameters"]
                        if isinstance(value.get("parameter_id"), str)
                    ),
                    "known_feature_ids": sorted(
                        value["feature_id"]
                        for value in target["features"]
                        if isinstance(value.get("feature_id"), str)
                    ),
                    "upstream_hashes": {
                        dependency: sha256_json(value)
                        for dependency, value in upstream.items()
                    },
                    "llm_judge_used": False,
                },
                "evidence_projection_manifest": manifest,
            },
            role=role,
            byte_budget=byte_budget,
        )
    raise ValueError(f"unsupported functional-edit projection role: {role}")
