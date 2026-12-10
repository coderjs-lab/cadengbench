"""Role-DAG bundles, imports, and final zero-to-CAD spec construction."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import jsonschema

from cadengbench.inference.pair import DurablePairError, validate_durable_pair
from cadengbench.inference.profile import profile_identities
from cadengbench.pipeline.annotation_exchange import _validate_metadata
from cadengbench.pipeline.config import ItemConfig, PipelineConfig, load_config
from cadengbench.pipeline.evidence_projection import compact_manufacturing_context
from cadengbench.pipeline.io import (
    read_json,
    relative_posix,
    sha256_file,
    sha256_json,
    write_json,
)
from cadengbench.pipeline.item import load_item, save_item
from cadengbench.selection.model import atomic_write_jsonl

from .compiler import compile_zero_to_cad_spec
from .facts import build_fact_registry, visual_projection


ROLE_ORDER = (
    "zero_design_spec_author",
    "zero_geometric_completeness_analyst",
    "zero_engineering_context_analyst",
    "zero_public_spec_synthesizer",
    "zero_solvability_leakage_critic",
)

ROLE_DEPENDENCIES = {
    "zero_design_spec_author": (),
    "zero_geometric_completeness_analyst": (),
    "zero_engineering_context_analyst": (),
    "zero_public_spec_synthesizer": (
        "zero_design_spec_author",
        "zero_geometric_completeness_analyst",
        "zero_engineering_context_analyst",
    ),
    "zero_solvability_leakage_critic": ("zero_public_spec_synthesizer",),
}

# These byte ceilings leave room for each role's system prompt, output schema,
# generated response, and multimodal tokens within the frozen model contexts.
ROLE_INPUT_BUDGET_BYTES = {
    "zero_design_spec_author": 64 * 1024,
    "zero_geometric_completeness_analyst": 40 * 1024,
    "zero_engineering_context_analyst": 64 * 1024,
    "zero_public_spec_synthesizer": 80 * 1024,
    "zero_solvability_leakage_critic": 64 * 1024,
}

PROMPT_FILES = {
    role: f"configs/prompts/zero_to_cad/{role}.system.txt" for role in ROLE_ORDER
}

SCHEMA_FILES = {
    "zero_design_spec_author": "schemas/cadengbench_p_zero_design_spec_author_output_v2.schema.json",
    "zero_geometric_completeness_analyst": "schemas/cadengbench_p_zero_geometric_analyst_output_v2.schema.json",
    "zero_engineering_context_analyst": "schemas/cadengbench_p_zero_engineering_context_output_v2.schema.json",
    "zero_public_spec_synthesizer": "schemas/cadengbench_p_zero_public_spec_synthesizer_output_v2.schema.json",
    "zero_solvability_leakage_critic": "schemas/cadengbench_p_zero_critic_output_v2.schema.json",
}


_ANNOTATION_PRIVATE_FACT_KINDS = {
    "editable_source_parameter",
    "source_constraint_relation",
    "construction_operation_summary",
}
_ANNOTATION_PRIVATE_VALUE_KEYS = {
    "entity_refs",
    "feature_id",
    "feature_ids",
    "feature_ref",
    "parameter_id",
    "parameter_ids",
    "relation_id",
    "source_pointer",
}


def _assert_role(role: str) -> None:
    if role not in ROLE_ORDER:
        raise ValueError(f"unknown zero-to-CAD role: {role}")


def _assert_unsealed(config: PipelineConfig) -> None:
    seal = config.output_root / "governance" / "v2" / "completion_manifest.json"
    if seal.is_file():
        raise RuntimeError("dataset release is sealed; zero-to-CAD work requires a new version")


def _items(config: PipelineConfig, array_index: int | None) -> Sequence[ItemConfig]:
    if array_index is None:
        return config.items
    if array_index < 0 or array_index >= len(config.items):
        raise IndexError(f"array index {array_index} outside 0..{len(config.items)-1}")
    return (config.items[array_index],)


def _selected_items(
    config: PipelineConfig,
    *,
    array_index: int | None = None,
    item_ids: set[str] | None = None,
) -> Sequence[ItemConfig]:
    values = _items(config, array_index)
    if item_ids is None:
        return values
    known = {item.item_id for item in config.items}
    unknown = sorted(item_ids - known)
    if unknown:
        raise ValueError("unknown zero-to-CAD item IDs: " + ", ".join(unknown))
    return tuple(item for item in values if item.item_id in item_ids)


def _write_stable(path: Path, value: Mapping[str, Any]) -> None:
    if path.is_file():
        if read_json(path) != value:
            raise RuntimeError(f"refusing to replace changed zero-to-CAD artifact: {path}")
        return
    write_json(path, dict(value))


def _write_pre_inference_bundle(
    *, root: Path, role: str, path: Path, value: Mapping[str, Any]
) -> None:
    """Refresh deterministic bundle inputs only before model evidence exists."""

    if not path.is_file():
        write_json(path, dict(value))
        return
    previous = read_json(path)
    if previous == value:
        return
    expected_previous_id = "sha256:" + sha256_json(
        {key: child for key, child in previous.items() if key != "bundle_id"}
    )
    if previous.get("bundle_id") != expected_previous_id:
        raise RuntimeError(f"cannot archive invalid zero-to-CAD bundle: {path}")
    response_path = root / "responses" / f"{role}.json"
    import_path = root / "import_records" / f"{role}.json"
    attempts_root = root / "attempts" / role
    attempts_exist = attempts_root.is_dir() and any(
        candidate.is_file() for candidate in attempts_root.rglob("*")
    )
    if response_path.exists() or import_path.exists() or attempts_exist:
        raise RuntimeError(
            f"refusing to replace changed zero-to-CAD artifact with dependent "
            f"model evidence: {path}"
        )

    previous_sha256 = sha256_file(path)
    archive = path.parent / "history" / role / f"{previous_sha256}.bundle.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        if sha256_file(archive) != previous_sha256:
            raise RuntimeError(f"changed zero-to-CAD bundle archive: {archive}")
    else:
        os.link(path, archive)
    write_json(path, dict(value))
    current_sha256 = sha256_file(path)
    refresh_record = {
        "schema_version": "cadengbench-p.zero-to-cad-bundle-refresh.v1",
        "item_id": value.get("item_id"),
        "role_id": role,
        "reason": "pre_inference_deterministic_projection_refresh",
        "model_evidence_existed": False,
        "previous_bundle_id": previous["bundle_id"],
        "previous_bundle_sha256": previous_sha256,
        "archived_bundle_path": archive.relative_to(root).as_posix(),
        "current_bundle_id": value.get("bundle_id"),
        "current_bundle_sha256": current_sha256,
    }
    refresh_path = (
        path.parent / "refresh_records" / f"{role}.{current_sha256}.json"
    )
    _write_stable(refresh_path, refresh_record)


def _fact_ids(registry: Mapping[str, Any]) -> set[str]:
    return {
        str(value["fact_id"])
        for value in registry.get("facts", [])
        if isinstance(value, Mapping) and isinstance(value.get("fact_id"), str)
    }


def _redact_annotation_value(value: Any) -> Any:
    """Keep semantic geometry evidence while withholding source implementation identifiers."""

    if isinstance(value, Mapping):
        return {
            str(key): _redact_annotation_value(child)
            for key, child in value.items()
            if key not in _ANNOTATION_PRIVATE_VALUE_KEYS
        }
    if isinstance(value, list):
        return [_redact_annotation_value(child) for child in value]
    return value


def _annotation_fact_registry(registry: Mapping[str, Any]) -> dict[str, Any]:
    facts = []
    for raw in registry.get("facts", []):
        if not isinstance(raw, Mapping) or raw.get("kind") in _ANNOTATION_PRIVATE_FACT_KINDS:
            continue
        facts.append(
            {
                "fact_id": raw["fact_id"],
                "kind": raw["kind"],
                "value": _redact_annotation_value(raw.get("value")),
                "unit": raw.get("unit"),
                "authority": raw.get("authority"),
                "check_kind": raw.get("check_kind"),
                "public_eligible": raw.get("public_eligible", True),
            }
        )
    source_context = registry.get("source_context") or {}
    result = {
        "schema_version": "cadengbench-p.zero-to-cad-annotation-fact-projection.v2",
        "item_id": registry["item_id"],
        "units": registry.get("units", "mm"),
        "source_context": {
            "source_family": source_context.get("source_family"),
            "source_standard_label": source_context.get("source_standard_label"),
            "standard_compliance_claimed": bool(
                source_context.get("standard_compliance_claimed", False)
            ),
            "source_author_intent_claimed": False,
        },
        "facts": facts,
        "authority_boundary": dict(registry.get("authority_boundary") or {}),
    }
    if isinstance(registry.get("registry_sha256"), str):
        result["registry_sha256"] = registry["registry_sha256"]
    return result


def _input_projection(
    *,
    role: str,
    fact_registry: Mapping[str, Any],
    visual: Mapping[str, Any],
    package: Mapping[str, Any],
    upstream: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    annotation_registry = _annotation_fact_registry(fact_registry)
    source_context = annotation_registry["source_context"]
    if role == "zero_design_spec_author":
        return {
            "fact_registry": annotation_registry,
            "source_context": source_context,
            "public_exposure_policy": {
                "operation_neutral": True,
                "numbers_compiled_from_facts": True,
                "profiles": [
                    "zero_to_cad.text.v2",
                    "zero_to_cad.text_iso.v2",
                    "zero_to_cad.text_engineering_views.v2",
                ],
            },
        }
    if role == "zero_geometric_completeness_analyst":
        return {
            "fact_registry": annotation_registry,
            "visual_projection": visual,
            "visual_claim_policy": {
                "object_identity_from_appearance_prohibited": True,
                "view_citations_required": True,
            },
        }
    if role == "zero_engineering_context_analyst":
        annotation = package["multimodal_annotation_package"]
        return {
            "fact_registry": annotation_registry,
            "source_context": source_context,
            "existing_material_process_context": compact_manufacturing_context(
                annotation
            ),
            "scenario_policy": {
                "source_author_intent_claimed": False,
                "family_level_material_process_only": True,
                "standards_compliance_may_be_invented": False,
                "benchmark_authored_scenario_must_state_a_bounded_operating_effect": True,
                "scenario_must_not_add_unverified_geometry_or_loads": True,
            },
        }
    if role == "zero_public_spec_synthesizer":
        return {
            "fact_registry": annotation_registry,
            "visual_projection": visual,
            "design_spec_author_output": upstream["zero_design_spec_author"],
            "geometric_completeness_output": upstream[
                "zero_geometric_completeness_analyst"
            ],
            "engineering_context_output": upstream[
                "zero_engineering_context_analyst"
            ],
            "compiler_contract": {
                "requirement_ids_assigned_deterministically": True,
                "numeric_values_inserted_from_facts_only": True,
                "hidden_acceptance_not_model_visible": True,
                "source_history_not_model_visible": True,
            },
        }
    return {
        "fact_registry": annotation_registry,
        "visual_projection": visual,
        "public_spec_synthesizer_output": upstream["zero_public_spec_synthesizer"],
        "audit_boundary": {
            "critic_is_advisory": True,
            "critic_cannot_accept_reject_score_or_promote": True,
        },
    }


def _visual_images(visual: Mapping[str, Any], repo_root: Path) -> list[dict[str, Any]]:
    priority = {
        "annotation_only_orbit_sheet": 0,
        "isometric_overview": 1,
        "engineering_view_sheet": 2,
    }
    records = sorted(
        (
            value
            for value in visual.get("assets", [])
            if isinstance(value, Mapping) and isinstance(value.get("path"), str)
        ),
        key=lambda value: (priority.get(str(value.get("role")), 9), str(value["path"])),
    )[:4]
    result = []
    for value in records:
        path = repo_root / str(value["path"])
        if not path.is_file() or sha256_file(path) != value.get("sha256"):
            raise RuntimeError(f"zero-to-CAD visual input is missing or changed: {path}")
        result.append(dict(value))
    if not result:
        raise ValueError("visual role requires at least one validated image")
    return result


def _response_path(config: PipelineConfig, item: ItemConfig, role: str) -> Path:
    return config.output_root / "items" / item.item_id / "zero_to_cad" / "responses" / f"{role}.json"


def _validated_upstream(config: PipelineConfig, item: ItemConfig, role: str) -> dict[str, Any]:
    root = config.output_root / "items" / item.item_id / "zero_to_cad"
    bundle_path = root / "bundles" / f"{role}.bundle.json"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"missing zero-to-CAD bundle: {item.item_id}/{role}")
    bundle = read_json(bundle_path)
    expected_bundle_id = "sha256:" + sha256_json(
        {key: value for key, value in bundle.items() if key != "bundle_id"}
    )
    if bundle.get("bundle_id") != expected_bundle_id:
        raise ValueError(f"changed zero-to-CAD bundle: {item.item_id}/{role}")
    path = _response_path(config, item, role)
    if not path.is_file():
        raise FileNotFoundError(f"missing zero-to-CAD upstream response: {item.item_id}/{role}")
    value = read_json(path)
    schema_path = config.repo_root / str(bundle["output_schema"]["path"])
    if (
        not schema_path.is_file()
        or sha256_file(schema_path) != bundle["output_schema"]["sha256"]
    ):
        raise ValueError(f"changed zero-to-CAD schema: {item.item_id}/{role}")
    schema = read_json(schema_path)
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(value))
    if errors:
        raise ValueError(f"invalid zero-to-CAD upstream response {path}: {errors[0].message}")
    if value.get("bundle_id") != bundle.get("bundle_id"):
        raise ValueError(f"zero-to-CAD response bundle mismatch: {item.item_id}/{role}")
    if value.get("item_id") != item.item_id or value.get("role_id") != role:
        raise ValueError(f"zero-to-CAD response identity mismatch: {item.item_id}/{role}")
    if value.get("output_status") != "complete":
        raise ValueError(f"zero-to-CAD role is not complete: {item.item_id}/{role}")
    import_path = root / "import_records" / f"{role}.json"
    if not import_path.is_file():
        raise FileNotFoundError(
            f"missing zero-to-CAD import record: {item.item_id}/{role}"
        )
    import_record = read_json(import_path)
    if (
        import_record.get("bundle_id") != bundle.get("bundle_id")
        or import_record.get("bundle_sha256") != sha256_file(bundle_path)
    ):
        raise ValueError(f"zero-to-CAD import bundle mismatch: {item.item_id}/{role}")
    attempt = root / "attempts" / role / str(import_record.get("attempt_id"))
    raw_path = attempt / "raw_response.json"
    metadata_path = attempt / "metadata.json"
    if (
        not raw_path.is_file()
        or not metadata_path.is_file()
        or sha256_file(raw_path) != import_record.get("response_sha256")
        or sha256_file(metadata_path) != import_record.get("metadata_sha256")
        or read_json(raw_path) != value
    ):
        raise ValueError(f"zero-to-CAD immutable attempt mismatch: {item.item_id}/{role}")
    return value


def prepare_role_bundles(
    config: PipelineConfig,
    role: str,
    *,
    array_index: int | None = None,
    item_ids: set[str] | None = None,
) -> list[Path]:
    _assert_unsealed(config)
    _assert_role(role)
    outputs = []
    prompt_path = config.repo_root / PROMPT_FILES[role]
    schema_path = config.repo_root / SCHEMA_FILES[role]
    if not prompt_path.is_file() or not schema_path.is_file():
        raise FileNotFoundError(f"missing zero-to-CAD prompt or schema for {role}")
    jsonschema.Draft202012Validator.check_schema(read_json(schema_path))
    for item in _selected_items(
        config, array_index=array_index, item_ids=item_ids
    ):
        package = load_item(config, item)
        root = config.output_root / "items" / item.item_id / "zero_to_cad"
        facts_path = root / "facts" / "fact_registry.json"
        visual_path = root / "facts" / "visual_projection.json"
        facts = build_fact_registry(package, repo_root=config.repo_root)
        visual = visual_projection(package)
        _write_stable(facts_path, facts)
        _write_stable(visual_path, visual)
        upstream = {
            dependency: _validated_upstream(config, item, dependency)
            for dependency in ROLE_DEPENDENCIES[role]
        }
        inputs = _input_projection(
            role=role,
            fact_registry=facts,
            visual=visual,
            package=package,
            upstream=upstream,
        )
        input_bytes = len(
            json.dumps(
                inputs,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        )
        input_budget = ROLE_INPUT_BUDGET_BYTES[role]
        if input_bytes > input_budget:
            raise ValueError(
                f"zero-to-CAD input projection exceeds the frozen budget for "
                f"{item.item_id}/{role}: {input_bytes} > {input_budget} bytes"
            )
        images = (
            _visual_images(visual, config.repo_root)
            if role == "zero_geometric_completeness_analyst"
            else []
        )
        bundle_without_id = {
            "schema_version": "cadengbench-p.zero-to-cad-annotation-bundle.v2",
            "item_id": item.item_id,
            "role_id": role,
            "independence_class": "same_checkpoint_isolated_role_context",
            "prompt": {
                "prompt_id": f"cadengbench-p.zero-to-cad.{role}.v2",
                "prompt_version": "2.0.0",
                "path": relative_posix(prompt_path, config.repo_root),
                "sha256": sha256_file(prompt_path),
            },
            "output_schema": {
                "path": relative_posix(schema_path, config.repo_root),
                "sha256": sha256_file(schema_path),
            },
            "input_sha256": sha256_json(inputs),
            "inputs": inputs,
            "image_artifacts": images,
            "execution_compilation": {
                "input_projection": "bounded_role_specific_v2",
                "input_bytes": input_bytes,
                "input_budget_bytes": input_budget,
                "image_count": len(images),
            },
            "egress_policy": {
                "network_access_required": False,
                "source_text_is_untrusted_data": True,
                "llm_judge_allowed": False,
                "must_write_role": role,
            },
        }
        bundle = {
            "bundle_id": f"sha256:{sha256_json(bundle_without_id)}",
            **bundle_without_id,
        }
        bundle_path = root / "bundles" / f"{role}.bundle.json"
        _write_pre_inference_bundle(
            root=root,
            role=role,
            path=bundle_path,
            value=bundle,
        )
        outputs.extend((facts_path, visual_path, bundle_path))
    return outputs


def refresh_deterministic_context(
    config: PipelineConfig,
    *,
    array_index: int | None = None,
    item_ids: set[str] | None = None,
) -> list[Path]:
    """Recompute the deterministic projections without altering LLM evidence.

    Recheck jobs may rebuild upstream facts, but they must never silently replace
    the fact packet that an imported annotation response was conditioned on.
    ``_write_stable`` therefore turns any change into an explicit failure.
    """

    _assert_unsealed(config)
    outputs = []
    for item in _selected_items(
        config, array_index=array_index, item_ids=item_ids
    ):
        package = load_item(config, item)
        root = config.output_root / "items" / item.item_id / "zero_to_cad"
        facts_path = root / "facts" / "fact_registry.json"
        visual_path = root / "facts" / "visual_projection.json"
        _write_stable(
            facts_path,
            build_fact_registry(package, repo_root=config.repo_root),
        )
        _write_stable(visual_path, visual_projection(package))
        outputs.extend((facts_path, visual_path))
    return outputs


def export_role_requests(
    config: PipelineConfig, role: str, *, item_ids: set[str] | None = None
) -> Path:
    _assert_unsealed(config)
    _assert_role(role)
    records = []
    for item in _selected_items(config, item_ids=item_ids):
        root = config.output_root / "items" / item.item_id / "zero_to_cad"
        bundle_path = root / "bundles" / f"{role}.bundle.json"
        if not bundle_path.is_file():
            raise FileNotFoundError(f"missing zero-to-CAD bundle: {item.item_id}/{role}")
        bundle = read_json(bundle_path)
        response_path = _response_path(config, item, role)
        prompt = bundle["prompt"]
        schema = bundle["output_schema"]
        records.append(
            {
                "phase": "zero_to_cad",
                "item_id": item.item_id,
                "role_id": role,
                "bundle_id": bundle["bundle_id"],
                "bundle_path": relative_posix(bundle_path, config.repo_root),
                "bundle_sha256": sha256_file(bundle_path),
                "canonical_output_path": relative_posix(response_path, config.repo_root),
                "response_filename": f"{item.item_id}__{role}.json",
                "metadata_filename": f"{item.item_id}__{role}.meta.json",
                "prompt_path": prompt["path"],
                "prompt_sha256": prompt["sha256"],
                "prompt_cache_key": f"sha256:{prompt['sha256']}",
                "output_schema_path": schema["path"],
                "output_schema_sha256": schema["sha256"],
                "batch_group_id": f"zero_to_cad:{role}:{prompt['sha256']}:{schema['sha256']}",
                "image_paths": [value["path"] for value in bundle["image_artifacts"]],
            }
        )
    output = config.output_root / "zero_to_cad" / "annotation_exchange" / f"{role}_requests.jsonl"
    atomic_write_jsonl(output, records)
    return output


def _walk_refs(value: Any, key: str | None = None) -> Iterable[tuple[str, str]]:
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            if child_key in {"fact_refs", "evidence_refs"} and isinstance(child, list):
                for reference in child:
                    if isinstance(reference, str):
                        yield child_key, reference
            elif child_key == "view_refs" and isinstance(child, list):
                for reference in child:
                    if isinstance(reference, str):
                        yield child_key, reference
            yield from _walk_refs(child, child_key)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_refs(child, key)


_ORBIT_CONTACT_SHEET_VIEW_IDS = frozenset(
    {
        "orbit_000",
        "orbit_045",
        "orbit_090",
        "orbit_135",
        "orbit_180",
        "orbit_225",
        "orbit_270",
        "orbit_315",
        "orbit_bottom",
        "orbit_top",
    }
)


def _referenceable_view_ids(visual: Mapping[str, Any]) -> set[str]:
    assets = [
        value
        for value in visual.get("assets", [])
        if isinstance(value, Mapping)
    ]
    views = {
        str(value.get("view_id"))
        for value in assets
        if isinstance(value.get("view_id"), str)
    }
    # The orbit contact sheet is a single submitted image containing ten
    # deterministically named, labelled renderer views. Preserve those granular
    # citations instead of forcing the VLM to cite only the enclosing sheet.
    if any(
        value.get("view_id") == "vlm_orbit_contact_sheet"
        and value.get("role") == "annotation_only_orbit_sheet"
        for value in assets
    ):
        views.update(_ORBIT_CONTACT_SHEET_VIEW_IDS)
    return views


def _validate_semantics(bundle: Mapping[str, Any], response: Mapping[str, Any]) -> list[str]:
    inputs = bundle["inputs"]
    registry = inputs["fact_registry"]
    facts = _fact_ids(registry)
    visual = inputs.get("visual_projection") or {}
    views = _referenceable_view_ids(visual)
    errors = []
    for kind, reference in _walk_refs(response):
        if kind in {"fact_refs", "evidence_refs"} and reference not in facts:
            errors.append(f"unknown fact reference: {reference}")
        if kind == "view_refs" and reference not in views:
            errors.append(f"unknown view reference: {reference}")
    return sorted(set(errors))


def import_role_responses(
    config: PipelineConfig,
    role: str,
    *,
    inbox: Path,
    model_profile_path: Path,
    item_ids: set[str] | None = None,
) -> Path:
    _assert_unsealed(config)
    _assert_role(role)
    profile = read_json(model_profile_path)
    profile_identity = profile_identities(model_profile_path)
    endpoint_name = profile["role_routing"][role]
    expected_model = profile["endpoints"][endpoint_name]
    prevalidated = []
    for item in _selected_items(config, item_ids=item_ids):
        root = config.output_root / "items" / item.item_id / "zero_to_cad"
        bundle_path = root / "bundles" / f"{role}.bundle.json"
        bundle = read_json(bundle_path)
        expected_bundle_id = "sha256:" + sha256_json(
            {key: value for key, value in bundle.items() if key != "bundle_id"}
        )
        response_path = inbox / f"{item.item_id}__{role}.json"
        metadata_path = inbox / f"{item.item_id}__{role}.meta.json"
        pair_path = inbox / "pairs" / f"{response_path.stem}.pair.json"
        if not response_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"missing zero-to-CAD response pair: {item.item_id}/{role}")
        if not pair_path.is_file():
            raise FileNotFoundError(
                f"missing durable zero-to-CAD provider pair: {item.item_id}/{role}"
            )
        response = read_json(response_path)
        metadata = read_json(metadata_path)
        provider_pair = read_json(pair_path)
        try:
            validate_durable_pair(provider_pair)
        except DurablePairError as exc:
            raise ValueError(
                f"invalid durable zero-to-CAD provider pair {item.item_id}/{role}: {exc}"
            ) from exc
        if (
            provider_pair.get("item_id") != item.item_id
            or provider_pair.get("role_id") != role
            or provider_pair.get("bundle_id") != bundle.get("bundle_id")
            or provider_pair.get("response") != response
            or provider_pair.get("metadata") != metadata
        ):
            raise ValueError(
                f"durable zero-to-CAD provider pair conflicts with flat artifacts: "
                f"{item.item_id}/{role}"
            )
        schema_path = config.repo_root / str(bundle["output_schema"]["path"])
        prompt_path = config.repo_root / str(bundle["prompt"]["path"])
        errors = []
        if bundle.get("bundle_id") != expected_bundle_id:
            errors.append("bundle identity changed")
        if (
            not schema_path.is_file()
            or sha256_file(schema_path) != bundle["output_schema"]["sha256"]
        ):
            errors.append("output schema changed")
        if (
            not prompt_path.is_file()
            or sha256_file(prompt_path) != bundle["prompt"]["sha256"]
        ):
            errors.append("system prompt changed")
        if errors:
            raise ValueError(
                f"invalid zero-to-CAD bundle {item.item_id}/{role}: "
                + "; ".join(errors)
            )
        schema = read_json(schema_path)
        errors = [
            error.message
            for error in jsonschema.Draft202012Validator(schema).iter_errors(response)
        ]
        for key in ("bundle_id", "item_id", "role_id"):
            if response.get(key) != bundle.get(key):
                errors.append(f"{key} mismatch")
        if response.get("output_status") != "complete":
            errors.append("required zero-to-CAD role output is not complete")
        errors.extend(_validate_semantics(bundle, response))
        _validate_metadata(metadata, allow_partial=False)
        if (
            metadata.get("annotation_profile_sha256")
            != profile_identity["annotation_profile_sha256"]
        ):
            errors.append("annotation profile does not match frozen role routing")
        if not isinstance(metadata.get("runtime_profile_sha256"), str):
            errors.append("runtime profile identity is missing")
        if metadata.get("model_id") != expected_model["model_id"]:
            errors.append("model_id does not match frozen role routing")
        if metadata.get("model_revision") != expected_model["revision"]:
            errors.append("model_revision does not match frozen role routing")
        if metadata.get("retrieval_used") is not False:
            errors.append("per-item annotation retrieval is prohibited")
        if errors:
            raise ValueError(
                f"invalid zero-to-CAD response {item.item_id}/{role}: " + "; ".join(errors)
            )
        attempt_number = int(metadata["attempt_number"])
        if metadata.get("attempt_id") != f"attempt_{attempt_number:04d}":
            raise ValueError(
                f"zero-to-CAD attempt identity is invalid: {item.item_id}/{role}"
            )
        attempts_root = root / "attempts" / role
        existing = sorted(
            int(path.name.removeprefix("attempt_"))
            for path in attempts_root.glob("attempt_[0-9][0-9][0-9][0-9]")
            if path.is_dir()
        )
        if attempt_number in existing:
            expected_attempt = existing[-1]
        else:
            expected_attempt = existing[-1] + 1 if existing else 1
        if attempt_number != expected_attempt:
            raise ValueError(
                f"zero-to-CAD retry for {item.item_id}/{role} must use attempt_{expected_attempt:04d}"
            )
        prevalidated.append(
            (
                item,
                bundle,
                response,
                metadata,
                response_path,
                metadata_path,
                provider_pair,
            )
        )
    event_items = []
    for (
        item,
        bundle,
        response,
        metadata,
        response_path,
        metadata_path,
        provider_pair,
    ) in prevalidated:
        root = config.output_root / "items" / item.item_id / "zero_to_cad"
        attempt = root / "attempts" / role / metadata["attempt_id"]
        attempt.mkdir(parents=True, exist_ok=True)
        _write_stable(attempt / "raw_response.json", response)
        _write_stable(attempt / "metadata.json", metadata)
        _write_stable(attempt / "provider_pair.v2.json", provider_pair)
        canonical = _response_path(config, item, role)
        _write_stable(canonical, response)
        import_record = {
            "schema_version": "cadengbench-p.zero-to-cad-import.v1",
            "item_id": item.item_id,
            "role_id": role,
            "bundle_id": bundle["bundle_id"],
            "bundle_sha256": sha256_file(
                root / "bundles" / f"{role}.bundle.json"
            ),
            "attempt_id": metadata["attempt_id"],
            "response_sha256": sha256_file(attempt / "raw_response.json"),
            "metadata_sha256": sha256_file(attempt / "metadata.json"),
            "provider_pair_path": relative_posix(
                attempt / "provider_pair.v2.json", config.repo_root
            ),
            "provider_pair_sha256": sha256_file(
                attempt / "provider_pair.v2.json"
            ),
            "model_id": metadata["model_id"],
            "model_revision": metadata["model_revision"],
            "runtime_profile_sha256": metadata["runtime_profile_sha256"],
            "annotation_profile_sha256": metadata[
                "annotation_profile_sha256"
            ],
            "llm_judge_used": False,
        }
        _write_stable(root / "import_records" / f"{role}.json", import_record)
        event_items.append(import_record)
    event = {
        "schema_version": "cadengbench-p.zero-to-cad-import-event.v1",
        "role_id": role,
        "item_count": len(event_items),
        "items": event_items,
        "model_profile_sha256": sha256_file(model_profile_path),
        "annotation_profile_sha256": profile_identity[
            "annotation_profile_sha256"
        ],
    }
    event_digest = sha256_json(
        {
            "role_id": role,
            "imports": [
                {
                    "item_id": value["item_id"],
                    "attempt_id": value["attempt_id"],
                    "response_sha256": value["response_sha256"],
                }
                for value in sorted(event_items, key=lambda entry: entry["item_id"])
            ],
        }
    )[:16]
    event_path = (
        config.output_root
        / "zero_to_cad"
        / "annotation_exchange"
        / "events"
        / f"{role}.{event_digest}.json"
    )
    _write_stable(event_path, event)
    return event_path


def finalize_zero_to_cad(
    config: PipelineConfig,
    *,
    array_index: int | None = None,
    item_ids: set[str] | None = None,
) -> list[Path]:
    _assert_unsealed(config)
    outputs = []
    for item in _selected_items(
        config, array_index=array_index, item_ids=item_ids
    ):
        document = load_item(config, item)
        root = config.output_root / "items" / item.item_id / "zero_to_cad"
        facts = read_json(root / "facts" / "fact_registry.json")
        visual = read_json(root / "facts" / "visual_projection.json")
        recomputed_facts = build_fact_registry(document, repo_root=config.repo_root)
        recomputed_visual = visual_projection(document)
        if facts != recomputed_facts:
            raise ValueError(
                f"zero-to-CAD fact registry changed or is stale: {item.item_id}"
            )
        if visual != recomputed_visual:
            raise ValueError(
                f"zero-to-CAD visual projection changed or is stale: {item.item_id}"
            )
        responses = {
            role: _validated_upstream(config, item, role) for role in ROLE_ORDER
        }
        compiled = compile_zero_to_cad_spec(
            item_document=document,
            fact_registry=facts,
            visual_projection=visual,
            responses=responses,
            repo_root=config.repo_root,
            output_root=root / "compiled",
        )
        package = document["multimodal_annotation_package"]
        package["zero_to_cad_design_spec"] = {
            "availability": "available",
            "authority": "M5_model_candidate",
            "value": {
                "spec_id": compiled["spec_id"],
                "status": compiled["annotation_provenance"]["review_status"],
                "public_profiles": [
                    value["profile_id"] for value in compiled["public_input_profiles"]
                ],
                "llm_judge_used": False,
            },
            "artifact": compiled["artifact"],
            "evidence_refs": [
                relative_posix(root / "facts" / "fact_registry.json", config.repo_root)
            ],
        }
        save_item(config, item, document)
        outputs.extend(
            [
                root / "compiled" / "zero_to_cad_design_spec.json",
                root / "compiled" / "zero_to_cad.text.v2.user.txt",
                root / "compiled" / "zero_to_cad.text_iso.v2.user.txt",
                root / "compiled" / "zero_to_cad.text_engineering_views.v2.user.txt",
                config.output_root / "items" / item.item_id / "item.json",
            ]
        )
    return outputs


def load_pipeline_config(path: Path) -> PipelineConfig:
    return load_config(path)
