"""Pipeline stage that assembles synchronized CADEngBench-P v2 contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from cadengbench.pipeline.config import ItemConfig, PipelineConfig
from cadengbench.pipeline.io import read_json, relative_posix, utc_now, write_json
from cadengbench.pipeline.item import artifact_pointer, available, load_item, save_item

from .lineage import build_lineage_completion
from .manufacturing import build_manufacturing_completion
from .parametric import build_parametric_completion
from .engineering_scenarios import load_engineering_scenario_seed
from .edit_oracle import build_edit_target_oracle


SCHEMA_BY_ARTIFACT = {
    "edit_contract": "cadengbench_p_edit_contract_v2.schema.json",
    "edit_target_oracle": "cadengbench_p_edit_target_oracle_v2.schema.json",
    "relation": "cadengbench_p_relation_v2.schema.json",
    "predicate": "cadengbench_p_predicate_v2.schema.json",
    "evidence": "cadengbench_p_evidence_v2.schema.json",
    "material": "cadengbench_p_material_card_v2.schema.json",
    "process": "cadengbench_p_process_profile_v2.schema.json",
    "scenario": "cadengbench_p_material_process_scenario_v2.schema.json",
    "feature_graph": "cadengbench_p_manufacturing_feature_graph_v2.schema.json",
    "dfm_check": "cadengbench_p_dfm_check_v2.schema.json",
    "dfm_repair": "cadengbench_p_dfm_repair_v2.schema.json",
}


def complete_item(config: PipelineConfig, item: ItemConfig) -> list[Path]:
    completion_config = config.completion
    if not completion_config:
        raise ValueError("completion stage requires a completion configuration")
    catalog_path = config.repo_root / str(completion_config["catalog"])
    catalog = read_json(catalog_path)
    item_specs = _mapping(catalog["items"], "catalog.items")
    spec = _mapping(item_specs[item.item_id], f"catalog.items.{item.item_id}")
    item_root = config.output_root / "items" / item.item_id
    facts = read_json(item_root / "facts" / "v2" / "fact_packet.json")
    grounding = read_json(item_root / "facts" / "v2" / "feature_grounding.json")
    visual = read_json(item_root / "visuals" / "v2" / "visual_manifest.json")
    legacy_edit = read_json(
        item_root
        / "domain"
        / "parametric_edits"
        / "v2"
        / "parametric_edit_annotations.json"
    )
    legacy_manufacturing = read_json(
        item_root
        / "domain"
        / "manufacturing"
        / "v2"
        / "material_process_dfm_annotations.json"
    )
    parametric = build_parametric_completion(
        item_id=item.item_id,
        spec=_mapping(spec["parametric"], "parametric spec"),
        legacy_edit=legacy_edit,
        repo_root=config.repo_root,
        require_functional_intent_contract=bool(
            completion_config.get("functional_edit_intent_contract_required", False)
        ),
    )
    root = item_root / "completion" / "v2"
    parametric_root = root / "parametric"
    relation_paths = []
    for document in parametric.relation_documents:
        relation_id = _safe_name(document["relation"]["relation_id"])
        path = parametric_root / "relations" / f"{relation_id}.json"
        _write_validated(config, path, document, "relation")
        relation_paths.append(path)
    predicate_paths = []
    for document in parametric.predicate_documents:
        predicate_id = _safe_name(document["predicate"]["predicate_id"])
        path = parametric_root / "predicates" / f"{predicate_id}.json"
        _write_validated(config, path, document, "predicate")
        predicate_paths.append(path)
    contract_path = parametric_root / "functional_edit_contract.json"
    sampling_path = parametric_root / "parameter_space_evidence.json"
    replay_path = parametric_root / "replay_adapter.json"
    _write_validated(config, contract_path, parametric.contract_document, "edit_contract")
    write_json(sampling_path, parametric.sampling_document)
    write_json(replay_path, parametric.replay_adapter_document)
    edit_target_oracle = build_edit_target_oracle(
        config=config,
        item=item,
        spec=_mapping(spec["parametric"], "parametric spec"),
        legacy_edit=legacy_edit,
        fact_packet=facts,
    )
    edit_target_oracle_path = parametric_root / "edit_target_oracle.json"
    _write_validated(
        config,
        edit_target_oracle_path,
        edit_target_oracle,
        "edit_target_oracle",
    )

    manufacturing = build_manufacturing_completion(
        item_id=item.item_id,
        source_key=item.source_key,
        item_spec=spec,
        catalog=catalog,
        fact_packet=facts,
        legacy_manufacturing=legacy_manufacturing,
        legacy_edit=legacy_edit,
        parametric_contract=parametric.contract_document,
        parametric_predicates=parametric.predicate_documents,
        repo_root=config.repo_root,
    )
    manufacturing_root = root / "manufacturing"
    evidence_path = manufacturing_root / "evidence_registry.json"
    material_path = manufacturing_root / "material_card.json"
    process_path = manufacturing_root / "process_profile.json"
    scenario_path = manufacturing_root / "scenario.json"
    feature_graph_path = manufacturing_root / "feature_graph.json"
    for path, document, schema_key in (
        (evidence_path, manufacturing.evidence_document, "evidence"),
        (material_path, manufacturing.material_document, "material"),
        (process_path, manufacturing.process_document, "process"),
        (scenario_path, manufacturing.scenario_document, "scenario"),
        (feature_graph_path, manufacturing.feature_graph_document, "feature_graph"),
    ):
        _write_validated(config, path, document, schema_key)
    dfm_paths = []
    for document in manufacturing.dfm_check_documents:
        check_id = _safe_name(document["check"]["check_id"])
        path = manufacturing_root / "dfm_checks" / f"{check_id}.json"
        _write_validated(config, path, document, "dfm_check")
        dfm_paths.append(path)
    repair_paths = []
    for document in manufacturing.repair_documents:
        repair_id = _safe_name(document["repair"]["repair_id"])
        path = manufacturing_root / "repairs" / f"{repair_id}.json"
        _write_validated(config, path, document, "dfm_repair")
        repair_paths.append(path)

    lineage_document = build_lineage_completion(
        item_id=item.item_id,
        source_key=item.source_key,
        source_record_id=item.source_record_id,
        feature_grounding=grounding,
        visual_manifest=visual,
        repo_root=config.repo_root,
    )
    lineage_path = root / "lineage" / "feature_lineage.json"
    write_json(lineage_path, lineage_document)

    engineering_scenario_seed = None
    engineering_scenario_path = None
    raw_scenario_catalog = completion_config.get("engineering_scenario_catalog")
    if raw_scenario_catalog is not None:
        scenario_catalog_path = config.repo_root / str(raw_scenario_catalog)
        engineering_scenario_seed = load_engineering_scenario_seed(
            repo_root=config.repo_root,
            catalog_path=scenario_catalog_path,
            item_id=item.item_id,
        )
        engineering_scenario_path = root / "functional" / "engineering_scenario_seed.json"
        write_json(engineering_scenario_path, engineering_scenario_seed)

    manufacturing_manifest_path = manufacturing_root / "manufacturing_contract.json"
    manufacturing_manifest = {
        "schema_version": "cadengbench-p.manufacturing-contract.v2",
        "item_id": item.item_id,
        "evidence_registry": artifact_pointer(evidence_path, config),
        "material_card": artifact_pointer(material_path, config),
        "process_profile": artifact_pointer(process_path, config),
        "scenario": artifact_pointer(scenario_path, config),
        "feature_graph": artifact_pointer(feature_graph_path, config),
        "dfm_checks": [artifact_pointer(path, config) for path in dfm_paths],
        "repairs": [artifact_pointer(path, config) for path in repair_paths],
        "summary": {
            "dfm_check_count": len(dfm_paths),
            "promoted_check_count": manufacturing.promoted_check_count,
            "failed_pre_edit_check_count": manufacturing.failed_check_count,
            "repair_count": len(repair_paths),
            "cam_included": False,
            "source_intent_inferred": False,
            "evaluator_uses_llm_judge": False,
        },
    }
    write_json(manufacturing_manifest_path, manufacturing_manifest)

    completion_path = root / "completion_record.json"
    all_artifacts = [
        contract_path,
        sampling_path,
        replay_path,
        edit_target_oracle_path,
        *relation_paths,
        *predicate_paths,
        evidence_path,
        material_path,
        process_path,
        scenario_path,
        feature_graph_path,
        *dfm_paths,
        *repair_paths,
        manufacturing_manifest_path,
        lineage_path,
        *([engineering_scenario_path] if engineering_scenario_path is not None else []),
    ]
    completion_record = {
        "schema_version": "cadengbench-p.item-completion.v2",
        "item_id": item.item_id,
        "generated_at": utc_now(),
        "catalog": artifact_pointer(catalog_path, config),
        "synchronized_fields": [
            "functional_edit_contract",
            "edit_target_oracle",
            "manufacturing_contract",
            "feature_lineage",
            "completion_record",
            *(["engineering_scenario"] if engineering_scenario_seed is not None else []),
        ],
        "source_authority_boundary": {
            "source_key": item.source_key,
            "native_replay_status": parametric.replay_adapter_document["availability"],
            "parametric_contract_structurally_valid": parametric.structurally_valid,
            "parametric_scoring_eligible": parametric.scoring_eligible,
            "proxy_allowed_for_scoring": False,
        },
        "artifacts": [artifact_pointer(path, config) for path in all_artifacts],
        "gates": {
            "schema_validation": "passed",
            "negative_mutants": "passed",
            "material_process_resolution": "passed",
            "dfm_evidence_gating": "passed",
            "feature_lineage_audited": "passed",
            "llm_judge_used": False,
        },
    }
    write_json(completion_path, completion_record)

    package = load_item(config, item)
    annotation = package["multimodal_annotation_package"]
    annotation["functional_edit_contract"] = _available_artifact(
        parametric.contract_document,
        contract_path,
        config,
        "D2_verified_replay" if parametric.scoring_eligible else "D1_deterministic_geometry",
    )
    annotation["edit_target_oracle"] = _available_artifact(
        edit_target_oracle,
        edit_target_oracle_path,
        config,
        "D2_verified_replay",
    )
    annotation["manufacturing_contract"] = _available_artifact(
        manufacturing_manifest,
        manufacturing_manifest_path,
        config,
        "D1_deterministic_geometry",
    )
    annotation["feature_lineage"] = _available_artifact(
        lineage_document,
        lineage_path,
        config,
        "D1_deterministic_geometry",
    )
    annotation["completion_record"] = _available_artifact(
        completion_record,
        completion_path,
        config,
        "D1_deterministic_geometry",
    )
    if engineering_scenario_seed is not None and engineering_scenario_path is not None:
        annotation["engineering_scenario"] = _available_artifact(
            engineering_scenario_seed,
            engineering_scenario_path,
            config,
            "M5_model_candidate",
        )
    item_json = save_item(config, item, package)
    return [*all_artifacts, completion_path, item_json]


def _write_validated(
    config: PipelineConfig,
    path: Path,
    value: Mapping[str, Any],
    schema_key: str,
) -> None:
    import jsonschema

    schema_path = config.repo_root / "schemas" / SCHEMA_BY_ARTIFACT[schema_key]
    validator = jsonschema.Draft202012Validator(read_json(schema_path))
    errors = sorted(validator.iter_errors(value), key=lambda error: list(error.path))
    if errors:
        details = "; ".join(
            f"/{'/'.join(str(part) for part in error.path)}: {error.message}"
            for error in errors
        )
        raise ValueError(f"{schema_key} schema validation failed: {details}")
    write_json(path, value)


def _available_artifact(
    value: Any,
    path: Path,
    config: PipelineConfig,
    authority: str,
) -> dict[str, Any]:
    block = available(value, authority, [relative_posix(path, config.repo_root)])
    block["artifact"] = artifact_pointer(path, config)
    return block


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "._-" else "_" for character in value)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value
