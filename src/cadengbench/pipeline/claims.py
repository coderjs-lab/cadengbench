"""Deterministic candidate import, verification, conflict, and promotion ledger."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import ItemConfig, PipelineConfig
from .io import (
    read_json,
    relative_posix,
    sha256_file,
    sha256_json,
    utc_now,
    write_json,
)
from .item import available, artifact_pointer, load_item, save_item
from .prompts import functional_edit_v2_authoring_enabled


PROHIBITED_MODEL_KEYS = {
    "accepted",
    "answer",
    "authority",
    "judge",
    "pass",
    "fail",
    "promoted",
    "promotion",
    "question",
    "score",
}

SOURCE_FACT_PREDICATES = {
    "construction.history_kind",
    "construction.operation_ids_in_order",
    "construction.operation_types_in_order",
    "construction.source_bound_parameter_ids_marked_editable",
    "construction.source_bound_parameter_ids_marked_noneditable",
    "construction.source_parameter_value",
}

DETERMINISTIC_GEOMETRY_PREDICATES = {
    "geometry.body_count",
    "geometry.face_count",
    "geometry.edge_count",
    "geometry.hole_count",
    "geometry.has_holes",
    "geometry.valid_solid",
    "construction.operation_type_present",
}

DETERMINISTIC_PREDICATES = SOURCE_FACT_PREDICATES | DETERMINISTIC_GEOMETRY_PREDICATES
DETERMINISTIC_PROMOTION_RULE_ID = "deterministic_predicate_v1"
MODEL_ORIGIN_AUTHORITY = "M5_model_candidate"
UNKNOWN_METADATA_STATUS = "unavailable_not_recorded"


def _prohibited_paths(
    value: Any, path: str = "", *, allowed_keys: set[str] | None = None
) -> list[str]:
    allowed_keys = allowed_keys or set()
    violations = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}/{key}"
            if key.lower() in PROHIBITED_MODEL_KEYS and key.lower() not in allowed_keys:
                violations.append(child_path)
            violations.extend(
                _prohibited_paths(child, child_path, allowed_keys=allowed_keys)
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            violations.extend(
                _prohibited_paths(
                    child,
                    f"{path}/{index}",
                    allowed_keys=allowed_keys,
                )
            )
    return violations


def _valid_refs(facts: dict[str, Any], visual: dict[str, Any], grounding: dict[str, Any]) -> set[str]:
    refs = set()
    refs.update(f"view:{record['view_id']}" for record in visual.get("core_views", []))
    refs.update(f"view:{record['view_id']}" for record in visual.get("vlm_view_bundle", {}).get("views", []))
    refs.update(f"feature:{record['feature_id']}" for record in grounding.get("features", []))
    refs.update(f"face:{record['entity_id']}" for record in facts.get("face_table", []))
    refs.update(f"edge:{record['entity_id']}" for record in facts.get("edge_table", []))
    refs.update(f"parameter:{record['parameter_id']}" for record in facts.get("parameter_table", []))
    refs.update(f"operation:{record['operation_id']}" for record in facts.get("operation_sequence", []))
    refs.update(
        f"relation:{record['relation_id']}"
        for record in facts.get("constraint_relations", [])
    )
    return refs


def _json_pointer_paths(value: Any, prefix: str = "") -> set[str]:
    paths: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            token = str(key).replace("~", "~0").replace("/", "~1")
            path = f"{prefix}/{token}"
            paths.add(path)
            paths.update(_json_pointer_paths(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            path = f"{prefix}/{index}"
            paths.add(path)
            paths.update(_json_pointer_paths(child, path))
    return paths


def _trusted_pointer_values(value: Any) -> set[str]:
    pointers: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"source_pointer", "json_pointer"} and isinstance(child, str):
                pointers.add(child)
            elif key.endswith("_refs") and isinstance(child, list):
                pointers.update(entry for entry in child if isinstance(entry, str))
            pointers.update(_trusted_pointer_values(child))
    elif isinstance(value, list):
        for child in value:
            pointers.update(_trusted_pointer_values(child))
    return pointers


def _bundle_valid_refs(
    config: PipelineConfig, bundle: dict[str, Any], base_refs: set[str]
) -> set[str]:
    refs = set(base_refs)
    for raw_path in (bundle.get("egress_policy") or {}).get("may_read_paths") or []:
        if not isinstance(raw_path, str):
            continue
        try:
            path = (config.repo_root / raw_path).resolve()
            path.relative_to(config.repo_root.resolve())
        except ValueError:
            continue
        if path.is_file():
            refs.add(f"artifact:{raw_path}")
    inputs = bundle.get("inputs") or {}
    refs.update(f"source:{pointer}" for pointer in _json_pointer_paths(bundle))
    refs.update(f"source:{pointer}" for pointer in _trusted_pointer_values(bundle))
    refs.update(f"source:{pointer}" for pointer in _json_pointer_paths(inputs))
    refs.update(f"source:{pointer}" for pointer in _trusted_pointer_values(inputs))
    for input_record in inputs.values() if isinstance(inputs, dict) else []:
        if not isinstance(input_record, dict) or "value" not in input_record:
            continue
        refs.update(
            f"source:{pointer}" for pointer in _json_pointer_paths(input_record["value"])
        )
    for generator_record in inputs.get("generator_outputs", []) if isinstance(inputs, dict) else []:
        if isinstance(generator_record, dict) and isinstance(
            generator_record.get("output"), dict
        ):
            refs.update(
                f"source:{pointer}"
                for pointer in _json_pointer_paths(generator_record["output"])
            )
    return refs


def _verify_predicate(claim: dict[str, Any], facts: dict[str, Any]) -> tuple[str, str | None]:
    predicate = claim.get("predicate") or claim.get("predicate_id")
    value = claim.get("value")
    expected: Any
    if predicate == "geometry.body_count":
        expected = facts["body_count"]
    elif predicate == "geometry.face_count":
        expected = facts["topology_summary"]["face_count"]
    elif predicate == "geometry.edge_count":
        expected = facts["topology_summary"]["edge_count"]
    elif predicate == "geometry.hole_count":
        expected = facts["hole_and_cavity_inventory"]["hole_count"]
    elif predicate == "geometry.has_holes":
        expected = facts["hole_and_cavity_inventory"]["hole_count"] > 0
    elif predicate == "geometry.valid_solid":
        expected = facts["topology_summary"]["is_valid"] and facts["body_count"] >= 1
    elif predicate == "construction.operation_type_present":
        expected = sorted(
            set(record["operation_type"] for record in facts["operation_sequence"])
        )
        if isinstance(value, str):
            return ("machine_verified", "operation_type_membership") if value in expected else (
                "contradicted",
                "operation type absent from native sequence",
            )
        return "unresolved", "predicate expects a string operation type"
    elif predicate == "construction.history_kind":
        expected = facts["source_history"]["history_kind"]
        if not isinstance(value, str):
            return "unresolved", "predicate expects a string history kind"
    elif predicate == "construction.operation_ids_in_order":
        expected = [record["operation_id"] for record in facts["operation_sequence"]]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            return "unresolved", "predicate expects an ordered string array"
    elif predicate == "construction.operation_types_in_order":
        expected = [record["operation_type"] for record in facts["operation_sequence"]]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            return "unresolved", "predicate expects an ordered string array"
    elif predicate in {
        "construction.source_bound_parameter_ids_marked_editable",
        "construction.source_bound_parameter_ids_marked_noneditable",
    }:
        editable = predicate.endswith("marked_editable")
        expected = sorted(
            record["parameter_id"]
            for record in facts["parameter_table"]
            if bool(record["editable"]) is editable
        )
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            return "unresolved", "predicate expects a parameter-ID array"
        value = sorted(value)
    elif predicate == "construction.source_parameter_value":
        subject_ids = claim.get("subject_ids") or claim.get("subject_refs") or []
        if len(subject_ids) != 1:
            return "unresolved", "source parameter predicate expects one parameter subject"
        parameters = {
            record["parameter_id"]: record for record in facts["parameter_table"]
        }
        parameter = parameters.get(subject_ids[0])
        if parameter is None:
            return "unresolved", "source parameter subject is absent from fact packet"
        expected = parameter["base_value"]
        claim_unit = claim.get("unit")
        if claim_unit is not None and claim_unit != parameter.get("unit"):
            return "contradicted", f"source parameter unit is {parameter.get('unit')!r}"
    else:
        return "unresolved", "no deterministic verifier registered"
    if predicate in {
        "geometry.body_count",
        "geometry.face_count",
        "geometry.edge_count",
        "geometry.hole_count",
    } and (not isinstance(value, int) or isinstance(value, bool)):
        return "unresolved", "predicate expects an integer value"
    if predicate in {"geometry.has_holes", "geometry.valid_solid"} and not isinstance(
        value, bool
    ):
        return "unresolved", "predicate expects a boolean value"
    if value == expected:
        return "machine_verified", "exact_fact_equality"
    return "contradicted", f"deterministic value is {expected!r}"


def _flatten_evidence_refs(records: list[Any]) -> list[str]:
    refs: list[str] = []
    for record in records:
        if isinstance(record, str):
            refs.append(record)
            continue
        if not isinstance(record, dict):
            continue
        if record.get("artifact_id"):
            refs.append(f"artifact:{record['artifact_id']}")
        if record.get("source_pointer"):
            refs.append(f"source:{record['source_pointer']}")
        if record.get("view_id"):
            refs.append(f"view:{record['view_id']}")
        for key, prefix in (
            ("feature_ids", "feature"),
            ("face_ids", "face"),
            ("edge_ids", "edge"),
            ("parameter_ids", "parameter"),
        ):
            refs.extend(f"{prefix}:{value}" for value in record.get(key) or [])
        if record.get("retrieval_record_id"):
            refs.append(f"retrieval:{record['retrieval_record_id']}")
    return sorted(set(refs))


def _bundle_schema_validate(
    config: PipelineConfig, bundle: dict[str, Any], output: dict[str, Any]
) -> list[str]:
    schema_record = bundle.get("output_schema") or {}
    raw_path = schema_record.get("path")
    expected_hash = schema_record.get("sha256")
    if not isinstance(raw_path, str) or not isinstance(expected_hash, str):
        return ["bundle output schema is missing or unhashed"]
    schema_path = (config.repo_root / raw_path).resolve()
    try:
        schema_path.relative_to(config.repo_root.resolve())
    except ValueError:
        return ["bundle output schema escapes repository"]
    if not schema_path.exists():
        return ["bundle output schema is missing"]
    if sha256_file(schema_path) != expected_hash:
        return ["bundle output schema changed after bundle freeze"]
    try:
        import jsonschema

        validator = jsonschema.Draft202012Validator(read_json(schema_path))
        return [error.message for error in sorted(validator.iter_errors(output), key=lambda error: list(error.path))]
    except ImportError:
        return ["jsonschema unavailable"]


def _schema_validate(
    config: PipelineConfig, bundle: dict[str, Any], output: dict[str, Any]
) -> list[str]:
    return _bundle_schema_validate(config, bundle, output)


def _critic_schema_validate(
    config: PipelineConfig, bundle: dict[str, Any], output: dict[str, Any]
) -> list[str]:
    return _bundle_schema_validate(config, bundle, output)


def _load_model_output(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        output = read_json(path)
    except (OSError, UnicodeError, ValueError) as exc:
        return None, [f"response is not valid JSON: {type(exc).__name__}: {exc}"]
    if not isinstance(output, dict):
        return None, ["response root must be a JSON object"]
    return output, []


def _build_run_record(
    *,
    item_id: str,
    role_id: str,
    bundle: dict[str, Any],
    bundle_path: Path,
    output_path: Path | None,
    parsed_output: dict[str, Any] | None,
    parse_status: str,
    validation_errors: list[str],
    attempt: int = 1,
    attempt_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build provenance from frozen artifacts without inventing provider metadata."""
    bundle_sha256 = sha256_file(bundle_path)
    response_exists = output_path is not None and output_path.is_file()
    metadata = (attempt_record or {}).get("metadata") or {}
    model_values = [
        metadata.get("model_provider"),
        metadata.get("model_id"),
        metadata.get("model_revision"),
    ]
    model_recorded = all(isinstance(value, str) and value for value in model_values)
    environment_digest = metadata.get("environment_digest")
    retrieval_refs = _retrieval_refs(parsed_output)
    imported_retrieval = metadata.get("retrieval_used") if attempt_record else None
    if attempt_record:
        retrieval_used = bool(imported_retrieval)
        retrieval_digest = metadata.get("retrieval_snapshot_sha256")
        retrieval_status = "recorded" if retrieval_used else "not_used"
    elif retrieval_refs:
        retrieval_used = None
        retrieval_digest = None
        retrieval_status = UNKNOWN_METADATA_STATUS
    else:
        retrieval_used = False
        retrieval_digest = None
        retrieval_status = "not_used"
    attempt_number = int((attempt_record or {}).get("attempt_number") or attempt)
    return {
        "run_id": f"{item_id}:{role_id}:attempt_{attempt}",
        "parent_run_id": None,
        "item_id": item_id,
        "role_id": role_id,
        "independence_class": bundle["independence_class"],
        "status": "completed" if response_exists else "output_missing",
        "prompt_id": bundle["prompt"]["prompt_id"],
        "prompt_version": bundle["prompt"]["prompt_version"],
        "prompt_sha256": bundle["prompt"]["sha256"],
        "schema_id": bundle["output_schema"]["path"],
        "schema_sha256": bundle["output_schema"]["sha256"],
        "bundle_id": bundle["bundle_id"],
        "bundle_sha256": bundle_sha256,
        "input_bundle_sha256": bundle_sha256,
        "input_payload_sha256": bundle["input_sha256"],
        "model_provider": metadata.get("model_provider") if model_recorded else None,
        "model_id": metadata.get("model_id") if model_recorded else None,
        "model_revision": metadata.get("model_revision") if model_recorded else None,
        "model_identity_status": "recorded" if model_recorded else UNKNOWN_METADATA_STATUS,
        "decoding_parameters": metadata.get("decoding_parameters"),
        "decoding_parameters_status": (
            "recorded"
            if isinstance(metadata.get("decoding_parameters"), dict)
            else UNKNOWN_METADATA_STATUS
        ),
        "seed": metadata.get("seed"),
        "seed_status": (
            "recorded" if isinstance(metadata.get("seed"), int) else UNKNOWN_METADATA_STATUS
        ),
        "max_output_tokens": metadata.get("max_output_tokens"),
        "max_output_tokens_status": (
            "recorded"
            if isinstance(metadata.get("max_output_tokens"), int)
            else UNKNOWN_METADATA_STATUS
        ),
        "retrieval_used": retrieval_used,
        "retrieval_snapshot_sha256": retrieval_digest,
        "retrieval_status": retrieval_status,
        "raw_request_artifact_type": "frozen_annotation_bundle",
        "raw_request_sha256": bundle_sha256,
        "raw_response_sha256": sha256_file(output_path) if response_exists else None,
        "parsed_output_sha256": (
            sha256_json(parsed_output) if parsed_output is not None else None
        ),
        "attempt_record_path": (attempt_record or {}).get("_record_path"),
        "immutable_raw_response_path": (attempt_record or {}).get(
            "immutable_raw_response_path"
        ),
        "provenance_complete": bool(
            (attempt_record or {}).get("provenance_complete", False)
        ),
        "environment_digest": environment_digest,
        "environment_digest_status": (
            "recorded" if environment_digest else UNKNOWN_METADATA_STATUS
        ),
        "attempt": attempt_number,
        "started_at": metadata.get("started_at"),
        "started_at_status": (
            "recorded" if metadata.get("started_at") else UNKNOWN_METADATA_STATUS
        ),
        "completed_at": metadata.get("completed_at"),
        "completed_at_status": (
            "recorded" if metadata.get("completed_at") else UNKNOWN_METADATA_STATUS
        ),
        "parse_status": parse_status,
        "validation_errors": list(dict.fromkeys(validation_errors)),
    }


def _retrieval_refs(value: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, dict):
        record_id = value.get("retrieval_record_id")
        if isinstance(record_id, str) and record_id:
            refs.add(record_id)
        for child in value.values():
            refs.update(_retrieval_refs(child))
    elif isinstance(value, list):
        for child in value:
            refs.update(_retrieval_refs(child))
    return refs


def _annotation_attempt_record(
    repo_root: Path, item_root: Path, role_id: str
) -> dict[str, Any] | None:
    path = item_root / "annotations" / "import_records" / f"{role_id}.json"
    if not path.is_file():
        return None
    record = read_json(path)
    record["_record_path"] = relative_posix(path, repo_root)
    return record


def _attempt_integrity_errors(
    repo_root: Path,
    attempt_record: dict[str, Any] | None,
    bundle: dict[str, Any],
    bundle_path: Path,
    output_path: Path,
) -> list[str]:
    if attempt_record is None:
        return []
    errors = []
    expected = {
        "bundle_id": bundle.get("bundle_id"),
        "bundle_sha256": sha256_file(bundle_path),
        "canonical_output_sha256": sha256_file(output_path),
    }
    for key, value in expected.items():
        if attempt_record.get(key) != value:
            errors.append(f"annotation import {key} mismatch")
    for path_key, hash_key in (
        ("immutable_raw_response_path", "raw_response_sha256"),
        ("metadata_path", "metadata_sha256"),
        ("attempt_v2_path", "attempt_v2_sha256"),
    ):
        path_value = attempt_record.get(path_key)
        path = repo_root / path_value if isinstance(path_value, str) else None
        if path is None or not path.is_file():
            errors.append(f"annotation import {path_key} is missing")
        elif sha256_file(path) != attempt_record.get(hash_key):
            errors.append(f"annotation import {hash_key} mismatch")
    attempt_path_value = attempt_record.get("attempt_v2_path")
    attempt_path = (
        repo_root / attempt_path_value
        if isinstance(attempt_path_value, str)
        else None
    )
    if attempt_path is not None and attempt_path.is_file():
        attempt = read_json(attempt_path)
        try:
            import jsonschema

            schema = read_json(
                repo_root / "schemas" / "cadengbench_p_annotation_attempt_v2.schema.json"
            )
            schema_errors = sorted(
                jsonschema.Draft202012Validator(schema).iter_errors(attempt),
                key=lambda error: list(error.path),
            )
            errors.extend(
                f"strict annotation attempt schema: {error.message}"
                for error in schema_errors
            )
        except ImportError:
            errors.append("jsonschema unavailable for strict annotation attempt")
        raw_path_value = attempt_record.get("immutable_raw_response_path")
        raw_path = repo_root / raw_path_value if isinstance(raw_path_value, str) else None
        metadata = attempt_record.get("metadata") or {}
        linked_values = {
            "attempt_id": (attempt.get("attempt_id"), attempt_record.get("attempt_id")),
            "item_id": (attempt.get("item_id"), attempt_record.get("item_id")),
            "role_id": (attempt.get("role_id"), attempt_record.get("role_id")),
            "request_sha256": (
                (attempt.get("request") or {}).get("sha256"),
                sha256_file(bundle_path),
            ),
            "response_sha256": (
                (attempt.get("response") or {}).get("sha256"),
                sha256_file(raw_path) if raw_path is not None and raw_path.is_file() else None,
            ),
            "model_id": (
                (attempt.get("model") or {}).get("id"),
                metadata.get("model_id"),
            ),
            "model_revision": (
                (attempt.get("model") or {}).get("revision"),
                metadata.get("model_revision"),
            ),
        }
        errors.extend(
            f"strict annotation attempt {key} mismatch"
            for key, (observed, expected_value) in linked_values.items()
            if observed != expected_value
        )
    return errors


def _run_records_schema_validate(repo_root: Path, output: dict[str, Any]) -> list[str]:
    schema_path = repo_root / "schemas" / "cadengbench_p_run_records_v1.schema.json"
    if not schema_path.exists():
        return ["run-record schema missing"]
    try:
        import jsonschema

        validator = jsonschema.Draft202012Validator(read_json(schema_path))
        errors = sorted(validator.iter_errors(output), key=lambda error: list(error.path))
        return [
            f"/{'/'.join(str(part) for part in error.path)}: {error.message}"
            for error in errors
        ]
    except ImportError:
        return ["jsonschema unavailable"]


def _expected_promotion_authority(predicate: str) -> str | None:
    if predicate in SOURCE_FACT_PREDICATES:
        return "S0_source_explicit"
    if predicate in DETERMINISTIC_GEOMETRY_PREDICATES:
        return "D1_deterministic_geometry"
    return None


def _is_supported_promotion(claim: dict[str, Any]) -> bool:
    if claim.get("status") != "promoted":
        return True
    expected_authority = _expected_promotion_authority(claim.get("predicate", ""))
    events = claim.get("event_log") or []
    states = [event.get("state") for event in events]
    promotion_events = [event for event in events if event.get("state") == "promoted"]
    return (
        expected_authority is not None
        and claim.get("verification_authority") == expected_authority
        and claim.get("promoted_by_rule_id") == DETERMINISTIC_PROMOTION_RULE_ID
        and "machine_verified" in states
        and len(promotion_events) == 1
        and promotion_events[0].get("rule_id") == DETERMINISTIC_PROMOTION_RULE_ID
        and states.index("machine_verified") < states.index("promoted")
    )


def _unsupported_promoted_count(claims: list[dict[str, Any]]) -> int:
    return sum(
        claim.get("status") == "promoted" and not _is_supported_promotion(claim)
        for claim in claims
    )


def promote_claims(config: PipelineConfig, item: ItemConfig) -> list[Path]:
    item_root = config.output_root / "items" / item.item_id
    package = load_item(config, item)
    annotation = package["multimodal_annotation_package"]
    facts = annotation["deterministic_fact_packet"]["value"]
    visual = annotation["visual_asset_manifest"]["value"]
    grounding = annotation["feature_grounding"]["value"]
    valid_refs = _valid_refs(facts, visual, grounding)
    bundle_index = read_json(item_root / "annotations" / "bundle_index.json")
    candidates = []
    functional_edit_candidates: list[dict[str, Any]] = []
    candidate_local_refs: set[str] = set()
    runs = []
    output_paths: list[Path] = []
    functional_edit_v2 = functional_edit_v2_authoring_enabled(
        getattr(config, "annotation", {})
    )
    for role_record in bundle_index["roles"]:
        role = role_record["role_id"]
        output_path = config.repo_root / role_record["candidate_output_path"]
        bundle_path = config.repo_root / role_record["bundle_path"]
        bundle = read_json(bundle_path)
        role_valid_refs = _bundle_valid_refs(config, bundle, valid_refs)
        attempt_record = _annotation_attempt_record(config.repo_root, item_root, role)
        attempt_number = int((attempt_record or {}).get("attempt_number") or 1)
        if not output_path.exists():
            runs.append(
                _build_run_record(
                    item_id=item.item_id,
                    role_id=role,
                    bundle=bundle,
                    bundle_path=bundle_path,
                    output_path=None,
                    parsed_output=None,
                    parse_status="output_missing",
                    validation_errors=[],
                    attempt=attempt_number,
                    attempt_record=attempt_record,
                )
            )
            continue
        output, load_errors = _load_model_output(output_path)
        if output is None:
            runs.append(
                _build_run_record(
                    item_id=item.item_id,
                    role_id=role,
                    bundle=bundle,
                    bundle_path=bundle_path,
                    output_path=output_path,
                    parsed_output=None,
                    parse_status="invalid",
                    validation_errors=load_errors,
                    attempt=attempt_number,
                    attempt_record=attempt_record,
                )
            )
            continue
        schema_errors = _schema_validate(config, bundle, output)
        prohibited = _prohibited_paths(
            output,
            allowed_keys={"authority"} if functional_edit_v2 else None,
        )
        validation_errors = [*schema_errors, *[f"prohibited field: {path}" for path in prohibited]]
        bundle_matches = output.get("bundle_id") == bundle["bundle_id"]
        if not bundle_matches:
            validation_errors.append("bundle_id mismatch")
        if output.get("item_id") != item.item_id:
            validation_errors.append("item_id mismatch")
        if output.get("role_id") != role:
            validation_errors.append("role_id mismatch")
        if functional_edit_v2:
            prompt_contract = bundle.get("prompt") or {}
            if output.get("prompt_id") != prompt_contract.get("prompt_id"):
                validation_errors.append("prompt_id mismatch")
            if output.get("prompt_version") != prompt_contract.get("prompt_version"):
                validation_errors.append("prompt_version mismatch")
        if role == "functional_edit_author":
            candidate_ids = [
                candidate.get("candidate_id")
                for candidate in output.get("functional_edit_candidates", [])
                if isinstance(candidate, dict)
                and isinstance(candidate.get("candidate_id"), str)
            ]
            duplicates = sorted(
                candidate_id
                for candidate_id in set(candidate_ids)
                if candidate_ids.count(candidate_id) > 1
            )
            if duplicates:
                validation_errors.append(
                    "duplicate functional edit candidate IDs: " + ", ".join(duplicates)
                )
        validation_errors.extend(
            _attempt_integrity_errors(
                config.repo_root,
                attempt_record,
                bundle,
                bundle_path,
                output_path,
            )
        )
        run_id = f"{item.item_id}:{role}:attempt_{attempt_number}"
        runs.append(
            _build_run_record(
                item_id=item.item_id,
                role_id=role,
                bundle=bundle,
                bundle_path=bundle_path,
                output_path=output_path,
                parsed_output=output,
                parse_status="valid" if not validation_errors else "invalid",
                validation_errors=validation_errors,
                attempt=attempt_number,
                attempt_record=attempt_record,
            )
        )
        if validation_errors:
            continue
        output_paths.append(output_path)
        if role == "functional_edit_author":
            for index, candidate in enumerate(output.get("functional_edit_candidates", [])):
                candidate_id = candidate["candidate_id"]
                local_ref = f"{role}:{candidate_id}"
                if local_ref in candidate_local_refs:
                    raise RuntimeError(
                        f"duplicate functional candidate reference after validation: {local_ref}"
                    )
                candidate_local_refs.add(local_ref)
                functional_edit_candidates.append(
                    {
                        "candidate_id": candidate_id,
                        "candidate_class": candidate["candidate_class"],
                        "candidate_status": candidate["candidate_status"],
                        "role_id": role,
                        "generated_by_run_id": run_id,
                        "source_output": {
                            "path": relative_posix(output_path, config.repo_root),
                            "sha256": sha256_file(output_path),
                            "json_pointer": f"/functional_edit_candidates/{index}",
                        },
                        "requires_human_review": candidate["requires_human_review"],
                        "must_be_deterministically_promoted": candidate[
                            "must_be_deterministically_promoted"
                        ],
                        "evaluator_uses_llm_judge": candidate[
                            "evaluator_uses_llm_judge"
                        ],
                    }
                )
            continue
        if role == "functional_edit_synthesizer":
            payload = output.get("payload") or {}
            candidate = payload.get("functional_edit_candidate")
            if not isinstance(candidate, dict):
                continue
            candidate_id = candidate["candidate_id"]
            local_ref = f"{role}:{candidate_id}"
            if local_ref in candidate_local_refs:
                raise RuntimeError(
                    f"duplicate functional candidate reference after validation: {local_ref}"
                )
            candidate_local_refs.add(local_ref)
            functional_edit_candidates.append(
                {
                    "candidate_id": candidate_id,
                    "candidate_class": candidate["candidate_class"],
                    "candidate_status": candidate["candidate_status"],
                    "role_id": role,
                    "generated_by_run_id": run_id,
                    "source_output": {
                        "path": relative_posix(output_path, config.repo_root),
                        "sha256": sha256_file(output_path),
                        "json_pointer": "/payload/functional_edit_candidate",
                    },
                    "scenario_provenance": candidate["scenario_provenance"],
                    "source_author_intent_claimed": candidate[
                        "source_author_intent_claimed"
                    ],
                    "requires_independent_multiagent_review": candidate[
                        "requires_independent_multiagent_review"
                    ],
                    "must_be_deterministically_promoted": candidate[
                        "must_be_deterministically_promoted"
                    ],
                    "evaluator_uses_llm_judge": candidate[
                        "evaluator_uses_llm_judge"
                    ],
                }
            )
            continue
        if functional_edit_v2:
            continue
        for raw_claim in output.get("claims", []):
            local_claim_id = raw_claim.get("local_claim_id") or raw_claim["claim_id"]
            candidate_local_refs.add(f"{role}:{local_claim_id}")
            claim_id = f"claim:{item.item_id}:{role}:{local_claim_id}"
            evidence_records = list(raw_claim.get("evidence_refs") or [])
            evidence_refs = _flatten_evidence_refs(evidence_records)
            unresolved_refs = [
                reference
                for reference in evidence_refs
                if reference not in role_valid_refs
            ]
            state = "candidate"
            event_reason = None
            if unresolved_refs:
                state = "unresolved"
                event_reason = f"unresolved evidence refs: {unresolved_refs}"
            else:
                state = "evidence_linked"
                state, event_reason = _verify_predicate(raw_claim, facts)
            event_log = [
                {"state": "candidate", "at": utc_now(), "rule_id": "model_output_import"}
            ]
            if state != "candidate":
                event_log.append(
                    {"state": state, "at": utc_now(), "rule_id": event_reason or "evidence_link"}
                )
            if state == "machine_verified":
                event_log.append(
                    {
                        "state": "promoted",
                        "at": utc_now(),
                        "rule_id": DETERMINISTIC_PROMOTION_RULE_ID,
                    }
                )
                final_state = "promoted"
                verification_authority = _expected_promotion_authority(
                    raw_claim.get("predicate_id") or raw_claim["predicate"]
                )
            else:
                final_state = state
                verification_authority = None
            candidates.append(
                {
                    "claim_id": claim_id,
                    "field_path": raw_claim.get("target_pointer") or raw_claim["field_path"],
                    "subject_ids": raw_claim.get("subject_refs") or raw_claim.get("subject_ids") or [],
                    "predicate": raw_claim.get("predicate_id") or raw_claim["predicate"],
                    "value": raw_claim.get("value"),
                    "unit": raw_claim.get("unit"),
                    "claim_type": "model_candidate",
                    "model_claim_type": raw_claim.get("claim_type"),
                    "origin_authority": MODEL_ORIGIN_AUTHORITY,
                    "verification_authority": verification_authority,
                    "confidence": raw_claim["confidence"],
                    "evidence_refs": evidence_refs,
                    "status": final_state,
                    "uncertainty_reason": raw_claim.get("uncertainty_reason"),
                    "required_verification": raw_claim.get("requested_verifier")
                    or raw_claim.get("required_verification"),
                    "concise_rationale": raw_claim.get("concise_rationale"),
                    "generated_by_run_id": run_id,
                    "promoted_by_rule_id": (
                        DETERMINISTIC_PROMOTION_RULE_ID if final_state == "promoted" else None
                    ),
                    "event_log": event_log,
                }
            )

    critic_reviews = []
    for critic_record in bundle_index.get("critics", []):
        role = critic_record["role_id"]
        output_path = config.repo_root / critic_record["critic_output_path"]
        bundle_path = config.repo_root / critic_record["bundle_path"]
        bundle = read_json(bundle_path)
        role_valid_refs = _bundle_valid_refs(config, bundle, valid_refs)
        attempt_record = _annotation_attempt_record(config.repo_root, item_root, role)
        attempt_number = int((attempt_record or {}).get("attempt_number") or 1)
        if not output_path.exists():
            runs.append(
                _build_run_record(
                    item_id=item.item_id,
                    role_id=role,
                    bundle=bundle,
                    bundle_path=bundle_path,
                    output_path=None,
                    parsed_output=None,
                    parse_status="output_missing",
                    validation_errors=[],
                    attempt=attempt_number,
                    attempt_record=attempt_record,
                )
            )
            continue
        output, load_errors = _load_model_output(output_path)
        if output is None:
            runs.append(
                _build_run_record(
                    item_id=item.item_id,
                    role_id=role,
                    bundle=bundle,
                    bundle_path=bundle_path,
                    output_path=output_path,
                    parsed_output=None,
                    parse_status="invalid",
                    validation_errors=load_errors,
                    attempt=attempt_number,
                    attempt_record=attempt_record,
                )
            )
            continue
        validation_errors = _critic_schema_validate(config, bundle, output)
        validation_errors.extend(
            f"prohibited field: {path}"
            for path in _prohibited_paths(
                output,
                allowed_keys={"authority"} if functional_edit_v2 else None,
            )
        )
        if output.get("bundle_id") != bundle["bundle_id"]:
            validation_errors.append("bundle_id mismatch")
        if output.get("item_id") != item.item_id:
            validation_errors.append("item_id mismatch")
        if output.get("role_id") != role:
            validation_errors.append("role_id mismatch")
        if functional_edit_v2:
            prompt_contract = bundle.get("prompt") or {}
            if output.get("prompt_id") != prompt_contract.get("prompt_id"):
                validation_errors.append("prompt_id mismatch")
            if output.get("prompt_version") != prompt_contract.get("prompt_version"):
                validation_errors.append("prompt_version mismatch")
        validation_errors.extend(
            _attempt_integrity_errors(
                config.repo_root,
                attempt_record,
                bundle,
                bundle_path,
                output_path,
            )
        )
        if not functional_edit_v2:
            for finding in output.get("findings", []):
                if finding.get("claim_id") not in candidate_local_refs:
                    validation_errors.append(
                        f"unknown generator claim reference: {finding.get('claim_id')}"
                    )
                evidence_refs = _flatten_evidence_refs(finding.get("evidence_refs") or [])
                unresolved_refs = [
                    reference
                    for reference in evidence_refs
                    if reference not in role_valid_refs
                ]
                if unresolved_refs:
                    validation_errors.append(
                        f"critic finding has unresolved evidence refs: {unresolved_refs}"
                    )
            for abstention in output.get("abstentions", []):
                if abstention.get("claim_id") not in candidate_local_refs:
                    validation_errors.append(
                        f"unknown generator claim reference: {abstention.get('claim_id')}"
                    )
        run_id = f"{item.item_id}:{role}:attempt_{attempt_number}"
        runs.append(
            _build_run_record(
                item_id=item.item_id,
                role_id=role,
                bundle=bundle,
                bundle_path=bundle_path,
                output_path=output_path,
                parsed_output=output,
                parse_status="valid" if not validation_errors else "invalid",
                validation_errors=validation_errors,
                attempt=attempt_number,
                attempt_record=attempt_record,
            )
        )
        if not validation_errors:
            audit = (output.get("payload") or {}).get("audit") if functional_edit_v2 else None
            critic_reviews.append(
                {
                    "role_id": role,
                    "run_id": run_id,
                    "findings": (
                        audit.get("findings", [])
                        if isinstance(audit, dict)
                        else output.get("findings", [])
                    ),
                    "abstentions": output.get("abstentions", []),
                    "output_status": output.get("output_status"),
                    **(
                        {
                            "audit_id": audit["audit_id"],
                            "audited_candidate_id": audit["audited_candidate_id"],
                            "source_output": {
                                "path": relative_posix(output_path, config.repo_root),
                                "sha256": sha256_file(output_path),
                                "json_pointer": "/payload/audit",
                            },
                        }
                        if isinstance(audit, dict)
                        else {}
                    ),
                }
            )
            output_paths.append(output_path)

    conflicts = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for claim in candidates:
        grouped[(claim["predicate"], sha256_json(claim["subject_ids"]))].append(claim)
    for (predicate, _), records in grouped.items():
        values = {sha256_json(record["value"]) for record in records}
        if len(values) > 1:
            conflicts.append(
                {
                    "conflict_id": f"conflict:{item.item_id}:{len(conflicts) + 1}",
                    "predicate": predicate,
                    "claim_ids": [record["claim_id"] for record in records],
                    "status": "unresolved_model_disagreement",
                    "promotion_effect": "none; agreement and disagreement are non-authoritative",
                }
            )

    promoted = [claim for claim in candidates if claim["status"] == "promoted"]
    fact_artifact = annotation["deterministic_fact_packet"]["artifact"]
    deterministic_text = {
        "global_geometry": {
            "text": (
                f"The canonical B-Rep contains {facts['body_count']} solid body or bodies, "
                f"{facts['topology_summary']['face_count']} faces, and "
                f"{facts['topology_summary']['edge_count']} edges."
            ),
            "claim_ids": [
                claim["claim_id"]
                for claim in promoted
                if claim["predicate"] in {"geometry.body_count", "geometry.face_count", "geometry.edge_count"}
            ],
            "generation_method": "deterministic_template_from_fact_packet",
            "authority": "D1_deterministic_geometry",
            "deterministic_evidence": {
                "artifact": fact_artifact,
                "json_pointers": [
                    "/body_count",
                    "/topology_summary/face_count",
                    "/topology_summary/edge_count",
                ],
            },
        },
        "feature_structure": {
            "text": (
                f"The deterministic cylindrical-face recognizer found "
                f"{facts['hole_and_cavity_inventory']['hole_count']} hole candidate(s)."
            ),
            "claim_ids": [
                claim["claim_id"]
                for claim in promoted
                if claim["predicate"] in {"geometry.hole_count", "geometry.has_holes"}
            ],
            "generation_method": "deterministic_template_from_fact_packet",
            "authority": "D1_deterministic_geometry",
            "deterministic_evidence": {
                "artifact": fact_artifact,
                "json_pointers": ["/hole_and_cavity_inventory/hole_count"],
            },
        },
        "construction_history": {
            "text": (
                f"The native history exposes {len(facts['operation_sequence'])} parsed operations "
                f"and {len(facts['parameter_table'])} numeric parameter bindings."
            ),
            "claim_ids": [],
            "generation_method": "deterministic_template_from_fact_packet",
            "authority": "S0_source_explicit",
            "deterministic_evidence": {
                "artifact": fact_artifact,
                "json_pointers": ["/operation_sequence", "/parameter_table"],
            },
        },
        "engineering_context": {
            "source_supported_text": None,
            "source_supported_claim_ids": [],
            "candidate_hypotheses": [
                claim["claim_id"]
                for claim in candidates
                if claim["field_path"].startswith("/text_annotations/engineering_context")
            ],
        },
        "controlled_tags": [],
    }
    ledger = {
        "ledger_version": "cadengbench-p.claim-ledger.v1",
        "item_id": item.item_id,
        "claims": candidates,
        "critic_reviews": critic_reviews,
        "promotion_policy": {
            "model_agreement_promotes": False,
            "confidence_promotes": False,
            "deterministic_predicates": sorted(DETERMINISTIC_PREDICATES),
        },
        "summary": {
            "candidate_count": len(candidates),
            "promoted_count": len(promoted),
            "contradicted_count": sum(claim["status"] == "contradicted" for claim in candidates),
            "unresolved_count": sum(claim["status"] == "unresolved" for claim in candidates),
            "unsupported_promoted_count": _unsupported_promoted_count(candidates),
        },
    }
    run_records = {
        "schema_version": "cadengbench-p.run-records.v1",
        "item_id": item.item_id,
        "runs": runs,
    }
    run_record_errors = _run_records_schema_validate(config.repo_root, run_records)
    if run_record_errors:
        raise ValueError("Invalid annotation run records: " + "; ".join(run_record_errors))
    claim_root = item_root / "claims"
    ledger_path = claim_root / "claim_ledger.json"
    functional_candidate_ledger_path = claim_root / "functional_edit_candidates.json"
    runs_path = item_root / "annotations" / "run_records.json"
    text_path = item_root / "annotations" / "text_annotations.json"
    conflicts_path = claim_root / "conflicts.json"
    write_json(ledger_path, ledger)
    write_json(runs_path, run_records)
    write_json(text_path, deterministic_text)
    write_json(conflicts_path, {"item_id": item.item_id, "conflicts": conflicts})
    output_paths.extend([ledger_path, runs_path, text_path, conflicts_path])
    if any(record["role_id"] == "functional_edit_author" for record in bundle_index["roles"]):
        functional_candidate_ledger = {
            "schema_version": "cadengbench-p.functional-edit-candidate-ledger.v1",
            "item_id": item.item_id,
            "records": functional_edit_candidates,
            "summary": {
                "candidate_count": len(functional_edit_candidates),
                "source_backed_count": sum(
                    record["candidate_class"] == "source_backed_functional_edit"
                    for record in functional_edit_candidates
                ),
                "benchmark_assigned_count": sum(
                    record["candidate_class"] == "benchmark_assigned_constrained_edit"
                    for record in functional_edit_candidates
                ),
                "llm_hypothesis_count": sum(
                    record["candidate_class"] == "llm_hypothesis_for_human_review"
                    for record in functional_edit_candidates
                ),
                "evaluator_uses_llm_judge": False,
            },
        }
        write_json(functional_candidate_ledger_path, functional_candidate_ledger)
        output_paths.append(functional_candidate_ledger_path)
        annotation["functional_edit_candidates"] = available(
            functional_candidate_ledger,
            MODEL_ORIGIN_AUTHORITY,
            [relative_posix(functional_candidate_ledger_path, config.repo_root)],
        )
        annotation["functional_edit_candidates"]["artifact"] = artifact_pointer(
            functional_candidate_ledger_path, config
        )
    elif any(
        record["role_id"] == "functional_edit_synthesizer"
        for record in bundle_index["roles"]
    ):
        review_by_candidate: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for review in critic_reviews:
            candidate_id = review.get("audited_candidate_id")
            if isinstance(candidate_id, str):
                review_by_candidate[candidate_id].append(review)
        records = []
        for candidate in functional_edit_candidates:
            reviews = review_by_candidate.get(candidate["candidate_id"], [])
            records.append(
                {
                    **candidate,
                    "independent_multiagent_reviews": [
                        {
                            key: review[key]
                            for key in (
                                "role_id",
                                "run_id",
                                "audit_id",
                                "source_output",
                                "output_status",
                                "findings",
                            )
                        }
                        for review in reviews
                    ],
                    "multiagent_review_completed": bool(reviews),
                    "blocking_finding_count": sum(
                        finding.get("severity") in {"high", "critical"}
                        for review in reviews
                        for finding in review["findings"]
                    ),
                    "deterministic_promotion_status": "not_run",
                }
            )
        functional_candidate_ledger = {
            "schema_version": "cadengbench-p.functional-edit-candidate-ledger.v2",
            "item_id": item.item_id,
            "records": records,
            "summary": {
                "candidate_count": len(records),
                "benchmark_authored_count": len(records),
                "independent_multiagent_audit_count": sum(
                    len(record["independent_multiagent_reviews"]) for record in records
                ),
                "blocking_finding_count": sum(
                    record["blocking_finding_count"] for record in records
                ),
                "deterministically_promoted_count": 0,
                "evaluator_uses_llm_judge": False,
            },
        }
        if records and records[0]["independent_multiagent_reviews"]:
            from cadengbench.completion.task_prompt_projection import (
                materialize_reviewed_task_prompts,
            )

            template_path = config.repo_root / str(
                config.completion["task_prompt_template"]
            )
            task_outputs = materialize_reviewed_task_prompts(
                repo_root=config.repo_root,
                item_root=item_root,
                package=package,
                candidate_output_path=(
                    config.repo_root / records[0]["source_output"]["path"]
                ),
                critic_output_path=(
                    config.repo_root
                    / records[0]["independent_multiagent_reviews"][0][
                        "source_output"
                    ]["path"]
                ),
                template_path=template_path,
            )
            output_paths.extend(task_outputs)
            status_path = (
                item_root
                / "completion"
                / "v2"
                / "task_prompts"
                / "materialization_status.json"
            )
            candidate_prompt_path = status_path.with_name(
                "candidate_model_prompt.json"
            )
            status = read_json(status_path)
            acceptance_path = status_path.with_name(
                "deterministic_acceptance_contract.json"
            )
            prompt_scoreable = (
                status["status"] == "materialized"
                and candidate_prompt_path.is_file()
                and acceptance_path.is_file()
            )
            prompt_materialization = {
                "status": status["status"],
                "scoreable": prompt_scoreable,
                "blocking_reasons": status["blocking_reasons"],
                "status_artifact": artifact_pointer(status_path, config),
            }
            if candidate_prompt_path.is_file():
                prompt_materialization["candidate_prompt_artifact"] = artifact_pointer(
                    candidate_prompt_path, config
                )
            if acceptance_path.is_file():
                prompt_materialization["deterministic_acceptance_artifact"] = (
                    artifact_pointer(acceptance_path, config)
                )
            records[0]["prompt_materialization"] = prompt_materialization
            records[0]["deterministic_promotion_status"] = (
                "verified_compiled" if prompt_scoreable else "blocked"
            )
            functional_candidate_ledger["summary"][
                "model_facing_candidate_prompt_count"
            ] = int(candidate_prompt_path.is_file())
            functional_candidate_ledger["summary"]["scoreable_prompt_count"] = int(
                prompt_scoreable
            )
            functional_candidate_ledger["summary"][
                "deterministically_promoted_count"
            ] = int(prompt_scoreable)
        write_json(functional_candidate_ledger_path, functional_candidate_ledger)
        output_paths.append(functional_candidate_ledger_path)
        annotation["functional_edit_candidates"] = available(
            functional_candidate_ledger,
            MODEL_ORIGIN_AUTHORITY,
            [relative_posix(functional_candidate_ledger_path, config.repo_root)],
        )
        annotation["functional_edit_candidates"]["artifact"] = artifact_pointer(
            functional_candidate_ledger_path, config
        )
    annotation["claim_ledger"] = available(
        ledger, "D1_deterministic_geometry", [relative_posix(ledger_path, config.repo_root)]
    )
    annotation["claim_ledger"]["artifact"] = artifact_pointer(ledger_path, config)
    annotation["text_annotations"] = available(
        deterministic_text, "D1_deterministic_geometry", [relative_posix(text_path, config.repo_root)]
    )
    annotation["text_annotations"]["artifact"] = artifact_pointer(text_path, config)
    annotation["annotation_runs"] = runs
    annotation["conflict_records"] = conflicts
    item_json = save_item(config, item, package)
    output_paths.append(item_json)
    return output_paths
