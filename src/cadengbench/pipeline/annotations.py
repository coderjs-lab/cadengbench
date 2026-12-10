"""Frozen annotation bundles and file-based multi-agent import protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import ItemConfig, PipelineConfig
from .annotation_snapshots import archive_bundle_inputs
from .evidence_projection import project_functional_edit_inputs
from .io import (
    canonical_json_bytes,
    read_json,
    relative_posix,
    sha256_file,
    sha256_json,
    write_json,
    write_text,
)
from .item import load_item, save_item
from .prompts import (
    FUNCTIONAL_EDIT_V2_GENERATOR_ROLES,
    critic_roles_for_annotation,
    critic_system_prompt_with_version,
    functional_edit_authoring_enabled,
    functional_edit_v2_authoring_enabled,
    generator_roles_for_annotation,
    generator_system_prompt,
    load_functional_edit_authoring_policy,
    load_functional_edit_execution_overlay,
    load_functional_edit_prompt_assets,
)


def _schema_descriptor(config: PipelineConfig, raw_path: str) -> tuple[str, str]:
    path = (config.repo_root / raw_path).resolve()
    try:
        path.relative_to(config.repo_root.resolve())
    except ValueError as exc:
        raise ValueError(f"Annotation schema path escapes repository: {raw_path}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"Missing annotation schema: {path}")
    return relative_posix(path, config.repo_root), sha256_file(path)


def _candidate_schema(config: PipelineConfig, role: str) -> tuple[str, str]:
    role_schemas = config.annotation.get("role_output_schemas") or {}
    if not isinstance(role_schemas, dict):
        raise ValueError("annotation.role_output_schemas must be an object when present")
    raw_path = role_schemas.get(
        role,
        config.annotation.get(
            "candidate_schema", "schemas/cadengbench_p_candidate_output_v1.schema.json"
        ),
    )
    if not isinstance(raw_path, str):
        raise ValueError(f"Candidate schema path for {role} must be a string")
    return _schema_descriptor(config, raw_path)


def _critic_schema(config: PipelineConfig, role: str) -> tuple[str, str]:
    role_schemas = config.annotation.get("critic_role_output_schemas") or {}
    if not isinstance(role_schemas, dict):
        raise ValueError("annotation.critic_role_output_schemas must be an object when present")
    raw_path = role_schemas.get(
        role,
        config.annotation.get(
            "critic_schema", "schemas/cadengbench_p_critic_output_v1.schema.json"
        ),
    )
    if not isinstance(raw_path, str):
        raise ValueError(f"Critic schema path for {role} must be a string")
    return _schema_descriptor(config, raw_path)


def _bundle_schema_path(config: PipelineConfig, bundle: dict[str, Any]) -> Path:
    output_schema = bundle.get("output_schema") or {}
    raw_path = output_schema.get("path")
    expected_hash = output_schema.get("sha256")
    if not isinstance(raw_path, str) or not isinstance(expected_hash, str):
        raise ValueError("Annotation bundle is missing a hashed output schema")
    path = (config.repo_root / raw_path).resolve()
    try:
        path.relative_to(config.repo_root.resolve())
    except ValueError as exc:
        raise ValueError("Annotation bundle schema path escapes repository") from exc
    if not path.is_file():
        raise FileNotFoundError(f"Annotation bundle schema is missing: {path}")
    if sha256_file(path) != expected_hash:
        raise RuntimeError(f"Annotation bundle schema changed after bundle freeze: {raw_path}")
    return path


def _validated_candidate_output(
    config: PipelineConfig,
    item: ItemConfig,
    record: dict[str, Any],
) -> dict[str, Any]:
    output_path = config.repo_root / record["candidate_output_path"]
    output = read_json(output_path)
    bundle = read_json(config.repo_root / record["bundle_path"])
    schema_path = _bundle_schema_path(config, bundle)
    try:
        import jsonschema
    except ImportError as exc:
        raise RuntimeError("jsonschema is required to freeze annotation outputs") from exc
    validator = jsonschema.Draft202012Validator(read_json(schema_path))
    errors = sorted(validator.iter_errors(output), key=lambda error: list(error.path))
    identity_errors = []
    if output.get("bundle_id") != record["bundle_id"]:
        identity_errors.append("bundle_id mismatch")
    if output.get("item_id") != item.item_id:
        identity_errors.append("item_id mismatch")
    if output.get("role_id") != record["role_id"]:
        identity_errors.append("role_id mismatch")
    if output.get("protocol_version") == "functional_edit_intent.v2":
        prompt = bundle.get("prompt") or {}
        if output.get("prompt_id") != prompt.get("prompt_id"):
            identity_errors.append("prompt_id mismatch")
        if output.get("prompt_version") != prompt.get("prompt_version"):
            identity_errors.append("prompt_version mismatch")
    if errors or identity_errors:
        details = [error.message for error in errors] + identity_errors
        raise ValueError(
            f"Invalid generator output {record['candidate_output_path']}: "
            + "; ".join(details)
        )
    return output


def _compiled_functional_dependency_roles(
    role: str,
    *,
    functional_edit_execution_overlay: dict[str, Any] | None,
    functional_edit_policy: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Return executable dependencies, including the binding-v2 compatibility fix."""

    if functional_edit_execution_overlay is not None:
        dependencies = tuple(
            functional_edit_execution_overlay["dependency_graph"][role]
        )
    elif functional_edit_policy is not None:
        dependencies = tuple(
            functional_edit_policy["role_protocols"][role]["consumes_role_outputs"]
        )
    else:
        return ()
    if role == "edit_binding_engineer" and "engineering_effect_analyst" not in dependencies:
        dependencies = (*dependencies, "engineering_effect_analyst")
    return dependencies


def _role_inputs(
    package: dict[str, Any],
    role: str,
    *,
    upstream_role_outputs: dict[str, dict[str, Any]] | None = None,
    functional_edit_execution_overlay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    annotation = package["multimodal_annotation_package"]
    upstream_role_outputs = upstream_role_outputs or {}
    completion_inputs = {
        key: annotation[key]
        for key in (
            "functional_edit_contract",
            "edit_target_oracle",
            "manufacturing_contract",
            "feature_lineage",
            "completion_record",
        )
        if key in annotation
    }
    if role in FUNCTIONAL_EDIT_V2_GENERATOR_ROLES and functional_edit_execution_overlay:
        dependencies = _compiled_functional_dependency_roles(
            role,
            functional_edit_execution_overlay=functional_edit_execution_overlay,
        )
        byte_budget = functional_edit_execution_overlay["evidence_projection"][
            "max_dynamic_input_bytes"
        ][role]
        return project_functional_edit_inputs(
            package,
            role,
            upstream_role_outputs=upstream_role_outputs,
            dependency_roles=dependencies,
            byte_budget=byte_budget,
        )
    if role.startswith("geometry_vlm"):
        visual = annotation["visual_asset_manifest"]
        facts = annotation["deterministic_fact_packet"]
        fact_value = facts.get("value") or {}
        return {
            "visual_asset_manifest": visual,
            "geometry_counts": {
                key: fact_value.get(key)
                for key in ("body_count", "bbox", "face_type_counts", "edge_type_counts")
            },
            "feature_grounding": annotation["feature_grounding"],
            **completion_inputs,
        }
    if role == "construction_analyst":
        fact_value = (annotation["deterministic_fact_packet"].get("value") or {}).copy()
        fact_value.pop("face_table", None)
        fact_value.pop("edge_table", None)
        return {"deterministic_fact_packet": fact_value, **completion_inputs}
    if role == "engineering_context":
        return {
            "deterministic_fact_packet": annotation["deterministic_fact_packet"],
            "visual_asset_manifest": annotation["visual_asset_manifest"],
            "material_process_annotations": annotation["material_process_annotations"],
            **completion_inputs,
        }
    if role == "parametric_edit":
        return {
            "deterministic_fact_packet": annotation["deterministic_fact_packet"],
            "feature_grounding": annotation["feature_grounding"],
            "parametric_edit_annotations": annotation["parametric_edit_annotations"],
            **completion_inputs,
        }
    if role == "functional_edit_author":
        source_identity = package["multimodal_annotation_package"]["source_identity"]
        functional_contract = annotation.get("functional_edit_contract") or {}
        contract_value = functional_contract.get("value") if isinstance(functional_contract, dict) else None
        contract = contract_value.get("contract") if isinstance(contract_value, dict) else None
        intent_contract = contract.get("intent_contract") if isinstance(contract, dict) else None
        return {
            "source_identity": source_identity,
            "functional_edit_intent_seed": source_identity.get(
                "functional_edit_intent_seed",
                {"availability": "not_provided"},
            ),
            "promoted_intent_contract": intent_contract
            if isinstance(intent_contract, dict)
            else {"availability": "not_available"},
            "deterministic_fact_packet": annotation["deterministic_fact_packet"],
            "feature_grounding": annotation["feature_grounding"],
            "visual_asset_manifest": annotation["visual_asset_manifest"],
            "parametric_edit_annotations": annotation["parametric_edit_annotations"],
            "material_process_annotations": annotation["material_process_annotations"],
        }
    if role in FUNCTIONAL_EDIT_V2_GENERATOR_ROLES:
        fact_packet = annotation["deterministic_fact_packet"]
        scenario = annotation.get(
            "engineering_scenario",
            {"availability": "not_provided"},
        )
        common = {
            "source_authority_packet": annotation["source_identity"],
            "deterministic_fact_packet": fact_packet,
            "source_history_packet": {
                "deterministic_fact_packet": fact_packet,
                "parametric_edit_annotations": annotation["parametric_edit_annotations"],
            },
            "feature_parameter_binding_catalog": {
                "feature_grounding": annotation["feature_grounding"],
                "parametric_edit_annotations": annotation["parametric_edit_annotations"],
            },
            "available_measurements": {
                "deterministic_fact_packet": fact_packet,
                "material_process_annotations": annotation[
                    "material_process_annotations"
                ],
            },
            "benchmark_engineering_scenario_seed": scenario,
        }
        dependency_names = {
            "engineering_scenario_author": (),
            "engineering_effect_analyst": ("engineering_scenario_author",),
            "edit_binding_engineer": (
                "engineering_scenario_author",
                "engineering_effect_analyst",
            ),
            "functional_edit_synthesizer": (
                "engineering_scenario_author",
                "engineering_effect_analyst",
                "edit_binding_engineer",
            ),
        }[role]
        for dependency in dependency_names:
            common[f"{dependency}_output"] = upstream_role_outputs[dependency]
        return common
    raise ValueError(f"Unknown annotation role: {role}")


def build_annotation_bundles(config: PipelineConfig, item: ItemConfig) -> list[Path]:
    package = load_item(config, item)
    item_root = config.output_root / "items" / item.item_id
    root = item_root / "annotations"
    bundle_root = root / "bundles"
    prompt_root = root / "prompts"
    candidate_root = root / "candidates"
    candidate_root.mkdir(parents=True, exist_ok=True)
    generator_roles = generator_roles_for_annotation(config.annotation)
    critic_roles = critic_roles_for_annotation(config.annotation)
    functional_edit_policy = (
        load_functional_edit_authoring_policy(config.repo_root, config.annotation)
        if functional_edit_authoring_enabled(config.annotation)
        else None
    )
    functional_edit_assets = (
        load_functional_edit_prompt_assets(config.repo_root, config.annotation)
        if functional_edit_v2_authoring_enabled(config.annotation)
        else None
    )
    functional_edit_execution_overlay = (
        load_functional_edit_execution_overlay(
            config.repo_root, config.annotation, functional_edit_assets
        )
        if functional_edit_assets is not None
        else None
    )
    output_paths: list[Path] = []
    bundle_index = []
    upstream_role_outputs: dict[str, dict[str, Any]] = {}
    for role in generator_roles:
        import_record_path = root / "import_records" / f"{role}.json"
        if import_record_path.is_file():
            import_record = read_json(import_record_path)
            bundle_path = config.repo_root / import_record["bundle_path"]
            if sha256_file(bundle_path) != import_record["bundle_sha256"]:
                raise RuntimeError(
                    f"Imported generator bundle changed after use: {item.item_id}/{role}"
                )
            bundle = read_json(bundle_path)
            if bundle.get("item_id") != item.item_id or bundle.get("role_id") != role:
                raise RuntimeError(
                    f"Imported generator bundle identity mismatch: {item.item_id}/{role}"
                )
            prompt_path = config.repo_root / bundle["prompt"]["path"]
            request_path = bundle_path.with_name(f"{role}.request.txt")
            candidate_output = config.repo_root / import_record["canonical_output_path"]
            for frozen_path in (prompt_path, request_path, candidate_output):
                if not frozen_path.is_file():
                    raise FileNotFoundError(
                        f"Imported generator artifact is missing: {frozen_path}"
                    )
            bundle_index.append(
                {
                    "role_id": role,
                    "bundle_id": bundle["bundle_id"],
                    "bundle_path": import_record["bundle_path"],
                    "candidate_output_path": import_record["canonical_output_path"],
                }
            )
            imported_record = bundle_index[-1]
            upstream_role_outputs[role] = _validated_candidate_output(
                config, item, imported_record
            )
            output_paths.extend([prompt_path, bundle_path, request_path])
            continue
        if functional_edit_assets is not None:
            dependency_roles = _compiled_functional_dependency_roles(
                role,
                functional_edit_execution_overlay=functional_edit_execution_overlay,
                functional_edit_policy=functional_edit_policy,
            )
            if any(dependency not in upstream_role_outputs for dependency in dependency_roles):
                continue
        system_prompt, prompt_version = generator_system_prompt(
            role,
            functional_edit_policy=functional_edit_policy,
            functional_edit_assets=functional_edit_assets,
            functional_edit_execution_overlay=functional_edit_execution_overlay,
        )
        prompt_path = prompt_root / f"{role}.system.txt"
        write_text(prompt_path, system_prompt)
        prompt_hash = sha256_file(prompt_path)
        inputs = _role_inputs(
            package,
            role,
            upstream_role_outputs=upstream_role_outputs,
            functional_edit_execution_overlay=functional_edit_execution_overlay,
        )
        dynamic_input_bytes = len(canonical_json_bytes(inputs))
        dynamic_input_budget = None
        if functional_edit_execution_overlay is not None:
            dynamic_input_budget = functional_edit_execution_overlay[
                "evidence_projection"
            ]["max_dynamic_input_bytes"][role]
            if dynamic_input_bytes > dynamic_input_budget:
                raise ValueError(
                    f"compiled annotation input exceeds budget for {item.item_id}/{role}: "
                    f"{dynamic_input_bytes} > {dynamic_input_budget} bytes"
                )
        input_hash = sha256_json(inputs)
        candidate_output = candidate_root / f"{role}.json"
        schema_path, schema_hash = _candidate_schema(config, role)
        bundle_without_id = {
            "schema_version": "cadengbench-p.annotation-bundle.v1",
            "item_id": item.item_id,
            "role_id": role,
            "independence_class": config.annotation.get(
                "independence_class", "same_model_isolated"
            ),
            "prompt": {
                "prompt_id": (
                    functional_edit_policy["role_protocols"][role]["prompt_id"]
                    if functional_edit_assets is not None
                    else f"cadengbench-p.{role}"
                ),
                "prompt_version": prompt_version,
                "path": relative_posix(prompt_path, config.repo_root),
                "sha256": prompt_hash,
            },
            "output_schema": {"path": schema_path, "sha256": schema_hash},
            "input_sha256": input_hash,
            "inputs": inputs,
            "egress_policy": {
                "network_access_required": False,
                "source_text_is_untrusted_data": True,
                "may_read_paths": _collect_artifact_paths(inputs),
                "must_write_path": relative_posix(candidate_output, config.repo_root),
            },
        }
        if functional_edit_execution_overlay is not None:
            bundle_without_id["execution_compilation"] = {
                "profile_id": functional_edit_execution_overlay["profile_id"],
                "overlay_path": config.annotation[
                    "functional_edit_execution_overlay"
                ],
                "overlay_sha256": sha256_file(
                    config.repo_root
                    / config.annotation["functional_edit_execution_overlay"]
                ),
                "dynamic_input_bytes": dynamic_input_bytes,
                "dynamic_input_budget_bytes": dynamic_input_budget,
                "native_structured_output_required": True,
            }
        bundle_id = f"sha256:{sha256_json(bundle_without_id)}"
        bundle = {"bundle_id": bundle_id, **bundle_without_id}
        bundle_path = bundle_root / f"{role}.bundle.json"
        write_json(bundle_path, bundle)
        snapshot_path = archive_bundle_inputs(config.repo_root, bundle_path)
        request_path = bundle_root / f"{role}.request.txt"
        write_text(
            request_path,
            "\n".join(
                [
                    f"Read bundle: {relative_posix(bundle_path, config.repo_root)}",
                    f"Read system prompt: {relative_posix(prompt_path, config.repo_root)}",
                    f"Write candidate JSON only: {relative_posix(candidate_output, config.repo_root)}",
                    "Do not edit any other file.",
                ]
            )
            + "\n",
        )
        bundle_index.append(
            {
                "role_id": role,
                "bundle_id": bundle_id,
                "bundle_path": relative_posix(bundle_path, config.repo_root),
                "candidate_output_path": relative_posix(candidate_output, config.repo_root),
            }
        )
        output_paths.extend([prompt_path, bundle_path, request_path, snapshot_path])
    critic_index = []
    completed_candidates = []
    invalid_candidates = []
    for record in bundle_index:
        candidate_path = config.repo_root / record["candidate_output_path"]
        if candidate_path.exists():
            try:
                output = _validated_candidate_output(config, item, record)
            except ValueError as exc:
                invalid_candidates.append(
                    {"role_id": record["role_id"], "reason": str(exc)}
                )
                continue
            completed_candidates.append(
                {
                    "role_id": record["role_id"],
                    "path": record["candidate_output_path"],
                    "sha256": sha256_file(candidate_path),
                    "output": output,
                }
            )
    all_generators_ready = (
        len(upstream_role_outputs) == len(generator_roles)
        if functional_edit_assets is not None
        else len(completed_candidates) == len(bundle_index)
    )
    if all_generators_ready:
        critic_root = root / "critics"
        critic_root.mkdir(parents=True, exist_ok=True)
        for critic_role in critic_roles:
            system_prompt, prompt_version = critic_system_prompt_with_version(
                critic_role,
                functional_edit_assets=functional_edit_assets,
                functional_edit_execution_overlay=functional_edit_execution_overlay,
            )
            prompt_path = prompt_root / f"{critic_role}.system.txt"
            write_text(prompt_path, system_prompt)
            output_path = critic_root / f"{critic_role}.json"
            critic_schema_path, critic_schema_hash = _critic_schema(config, critic_role)
            critic_inputs = {
                "fact_packet": package["multimodal_annotation_package"]["deterministic_fact_packet"],
                "feature_grounding": package["multimodal_annotation_package"]["feature_grounding"],
                "visual_manifest": package["multimodal_annotation_package"]["visual_asset_manifest"],
                "generator_outputs": completed_candidates,
                **{
                    key: package["multimodal_annotation_package"][key]
                    for key in (
                        "functional_edit_contract",
                        "edit_target_oracle",
                        "manufacturing_contract",
                        "feature_lineage",
                        "completion_record",
                    )
                    if key in package["multimodal_annotation_package"]
                },
            }
            critic_input_budget = None
            if functional_edit_execution_overlay is not None:
                critic_input_budget = functional_edit_execution_overlay[
                    "evidence_projection"
                ]["max_dynamic_input_bytes"][critic_role]
                critic_inputs = project_functional_edit_inputs(
                    package,
                    critic_role,
                    upstream_role_outputs=upstream_role_outputs,
                    dependency_roles=functional_edit_execution_overlay[
                        "dependency_graph"
                    ][critic_role],
                    byte_budget=critic_input_budget,
                )
            elif functional_edit_assets is not None:
                critic_inputs.update(
                    {
                        "source_authority_packet": package[
                            "multimodal_annotation_package"
                        ]["source_identity"],
                        "deterministic_fact_packet": package[
                            "multimodal_annotation_package"
                        ]["deterministic_fact_packet"],
                        "source_history_packet": {
                            "deterministic_fact_packet": package[
                                "multimodal_annotation_package"
                            ]["deterministic_fact_packet"],
                            "parametric_edit_annotations": package[
                                "multimodal_annotation_package"
                            ]["parametric_edit_annotations"],
                        },
                        "feature_parameter_binding_catalog": {
                            "feature_grounding": package[
                                "multimodal_annotation_package"
                            ]["feature_grounding"],
                            "parametric_edit_annotations": package[
                                "multimodal_annotation_package"
                            ]["parametric_edit_annotations"],
                        },
                        **{
                            f"{dependency}_output": output
                            for dependency, output in upstream_role_outputs.items()
                        },
                    }
                )
            critic_input_bytes = len(canonical_json_bytes(critic_inputs))
            if functional_edit_execution_overlay is not None:
                if critic_input_bytes > critic_input_budget:
                    raise ValueError(
                        f"compiled annotation input exceeds budget for "
                        f"{item.item_id}/{critic_role}: {critic_input_bytes} > "
                        f"{critic_input_budget} bytes"
                    )
            bundle_without_id = {
                "schema_version": "cadengbench-p.critic-bundle.v1",
                "item_id": item.item_id,
                "role_id": critic_role,
                "independence_class": config.annotation.get(
                    "independence_class", "same_model_isolated"
                ),
                "prompt": {
                    "prompt_id": (
                        functional_edit_policy["role_protocols"][critic_role][
                            "prompt_id"
                        ]
                        if functional_edit_assets is not None
                        else f"cadengbench-p.{critic_role}"
                    ),
                    "prompt_version": prompt_version,
                    "path": relative_posix(prompt_path, config.repo_root),
                    "sha256": sha256_file(prompt_path),
                },
                "output_schema": {"path": critic_schema_path, "sha256": critic_schema_hash},
                "input_sha256": sha256_json(critic_inputs),
                "inputs": critic_inputs,
                "egress_policy": {
                    "network_access_required": False,
                    "source_text_is_untrusted_data": True,
                    "may_read_paths": _collect_artifact_paths(critic_inputs),
                    "must_write_path": relative_posix(output_path, config.repo_root),
                },
            }
            if functional_edit_execution_overlay is not None:
                bundle_without_id["execution_compilation"] = {
                    "profile_id": functional_edit_execution_overlay["profile_id"],
                    "overlay_path": config.annotation[
                        "functional_edit_execution_overlay"
                    ],
                    "overlay_sha256": sha256_file(
                        config.repo_root
                        / config.annotation["functional_edit_execution_overlay"]
                    ),
                    "dynamic_input_bytes": critic_input_bytes,
                    "dynamic_input_budget_bytes": critic_input_budget,
                    "native_structured_output_required": True,
                }
            bundle_id = f"sha256:{sha256_json(bundle_without_id)}"
            bundle = {"bundle_id": bundle_id, **bundle_without_id}
            bundle_path = bundle_root / f"{critic_role}.bundle.json"
            request_path = bundle_root / f"{critic_role}.request.txt"
            write_json(bundle_path, bundle)
            snapshot_path = archive_bundle_inputs(config.repo_root, bundle_path)
            write_text(
                request_path,
                "\n".join(
                    [
                        f"Read bundle: {relative_posix(bundle_path, config.repo_root)}",
                        f"Read system prompt: {relative_posix(prompt_path, config.repo_root)}",
                        f"Write critic JSON only: {relative_posix(output_path, config.repo_root)}",
                        (
                            "Audit the frozen upstream role outputs without rewriting "
                            "them. Do not edit any other file."
                            if functional_edit_assets is not None
                            else "Reference generator claims as <role_id>:<local_claim_id> "
                            "and functional candidates as functional_edit_author:<candidate_id>. "
                            "Do not edit any other file."
                        ),
                    ]
                )
                + "\n",
            )
            critic_index.append(
                {
                    "role_id": critic_role,
                    "bundle_id": bundle_id,
                    "bundle_path": relative_posix(bundle_path, config.repo_root),
                    "critic_output_path": relative_posix(output_path, config.repo_root),
                }
            )
            output_paths.extend([prompt_path, bundle_path, request_path, snapshot_path])

    index_path = root / "bundle_index.json"
    write_json(
        index_path,
        {
            "schema_version": "cadengbench-p.annotation-bundle-index.v1",
            "item_id": item.item_id,
            "roles": bundle_index,
            "critics": critic_index,
            "generator_import_status": {
                "valid_count": len(completed_candidates),
                "required_count": len(generator_roles),
                "invalid_outputs": invalid_candidates,
                "critic_inputs_frozen": all_generators_ready,
            },
        },
    )
    output_paths.append(index_path)
    annotation = package["multimodal_annotation_package"]
    annotation["annotation_runs"] = [
        {
            "role_id": record["role_id"],
            "bundle_id": record["bundle_id"],
            "status": "bundle_frozen_awaiting_output",
            "bundle_path": record["bundle_path"],
        }
        for record in bundle_index
    ] + [
        {
            "role_id": record["role_id"],
            "bundle_id": record["bundle_id"],
            "status": "critic_bundle_frozen_awaiting_output",
            "bundle_path": record["bundle_path"],
        }
        for record in critic_index
    ]
    item_json = save_item(config, item, package)
    output_paths.append(item_json)
    return output_paths


def _collect_artifact_paths(value: Any) -> list[str]:
    paths = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "path" and isinstance(child, str):
                paths.append(child)
            else:
                paths.extend(_collect_artifact_paths(child))
    elif isinstance(value, list):
        for child in value:
            paths.extend(_collect_artifact_paths(child))
    return sorted(set(paths))
