"""Configuration loading and validation for CADEngBench-P builds."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from cadengbench.fusion360 import (
    OCC_RECONSTRUCTION_REPORT_FILENAME,
    OCC_RECONSTRUCTION_STEP_FILENAME,
)

from .io import resolve_repo_path, sha256_file, sha256_json
from .prompts import (
    FUNCTIONAL_EDIT_V2_CRITIC_ROLES,
    FUNCTIONAL_EDIT_V2_GENERATOR_ROLES,
    ROLE_SET_FUNCTIONAL_EDIT_INTENT_V1,
    annotation_role_set_version,
    functional_edit_authoring_enabled,
    functional_edit_v2_authoring_enabled,
    generator_roles_for_annotation,
    critic_roles_for_annotation,
    load_functional_edit_authoring_policy,
    load_functional_edit_execution_overlay,
    load_functional_edit_prompt_assets,
)


@dataclass(frozen=True)
class ItemConfig:
    item_id: str
    source_key: str
    source_dataset: str
    source_record_id: str
    input_dir: str
    canonical_step: str
    native_history: str
    source_license: str
    redistribution_status: str
    source_snapshot: str
    extra: dict[str, Any]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ItemConfig":
        required = (
            "item_id",
            "source_key",
            "source_dataset",
            "source_record_id",
            "input_dir",
            "canonical_step",
            "native_history",
            "source_license",
            "redistribution_status",
            "source_snapshot",
        )
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"Item config is missing: {', '.join(missing)}")
        return cls(
            **{key: value[key] for key in required},
            extra={key: item for key, item in value.items() if key not in required},
        )

    def as_dict(self) -> dict[str, Any]:
        result = {
            "item_id": self.item_id,
            "source_key": self.source_key,
            "source_dataset": self.source_dataset,
            "source_record_id": self.source_record_id,
            "input_dir": self.input_dir,
            "canonical_step": self.canonical_step,
            "native_history": self.native_history,
            "source_license": self.source_license,
            "redistribution_status": self.redistribution_status,
            "source_snapshot": self.source_snapshot,
        }
        result.update(self.extra)
        return result


@dataclass(frozen=True)
class PipelineConfig:
    path: Path
    repo_root: Path
    schema_version: str
    dataset_version: str
    run_id: str
    output_root_value: str
    stages: tuple[str, ...]
    items: tuple[ItemConfig, ...]
    rendering: dict[str, Any]
    annotation: dict[str, Any]
    manufacturing: dict[str, Any]
    raw: dict[str, Any]
    completion: dict[str, Any] = field(default_factory=dict)

    @property
    def output_root(self) -> Path:
        return resolve_repo_path(self.repo_root, self.output_root_value)

    @property
    def config_sha256(self) -> str:
        return sha256_json(self.raw)

    @property
    def lock_sha256(self) -> str:
        return str(self.raw.get("parent_config_sha256") or self.config_sha256)

    @property
    def is_shard(self) -> bool:
        return self.raw.get("profile_kind") == "shard"

    @property
    def is_completion_profile(self) -> bool:
        return self.schema_version == "cadengbench-p.multimodal-annotation.v2"

    def item_at(self, index: int) -> ItemConfig:
        if index < 0 or index >= len(self.items):
            raise IndexError(f"array index {index} outside 0..{len(self.items) - 1}")
        return self.items[index]


def find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "PROJECT_BRIEF.md").exists() and (candidate / "pyproject.toml").exists():
            return candidate
    raise ValueError(f"Could not find repository root from {start}")


def load_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path).resolve()
    repo_root = find_repo_root(config_path.parent)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    schema_name = {
        "cadengbench-p.multimodal-annotation.v1": "cadengbench_p_pipeline_config_v1.schema.json",
        "cadengbench-p.multimodal-annotation.v2": "cadengbench_p_pipeline_config_v2.schema.json",
    }.get(raw.get("schema_version"))
    if schema_name is None:
        raise ValueError(
            f"Unsupported pipeline schema_version: {raw.get('schema_version')!r}"
        )
    schema_path = repo_root / "schemas" / schema_name
    if not schema_path.is_file():
        raise FileNotFoundError(f"Missing pipeline configuration schema: {schema_path}")
    import jsonschema

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(raw), key=lambda error: list(error.path))
    if errors:
        details = "; ".join(
            f"/{'/'.join(str(part) for part in error.path)}: {error.message}"
            for error in errors
        )
        raise ValueError(f"Invalid pipeline configuration: {details}")
    annotation_config = raw["annotation"]
    expected_generator_roles = generator_roles_for_annotation(annotation_config)
    expected_critic_roles = critic_roles_for_annotation(annotation_config)
    if tuple(raw["annotation"]["generator_roles"]) != expected_generator_roles:
        raise ValueError(
            "Invalid pipeline configuration: annotation.generator_roles must match "
            f"the frozen role order {expected_generator_roles}"
        )
    if tuple(raw["annotation"]["critic_roles"]) != expected_critic_roles:
        raise ValueError(
            "Invalid pipeline configuration: annotation.critic_roles must match "
            f"the frozen role order {expected_critic_roles}"
        )
    if functional_edit_authoring_enabled(annotation_config):
        role_schemas = annotation_config.get("role_output_schemas")
        if not isinstance(role_schemas, dict):
            raise ValueError(
                f"{annotation_role_set_version(annotation_config)} requires "
                "annotation.role_output_schemas"
            )
        unexpected = sorted(set(role_schemas) - set(expected_generator_roles))
        if unexpected:
            raise ValueError(
                "role_output_schemas includes unknown generator roles: "
                + ", ".join(unexpected)
            )
        if functional_edit_v2_authoring_enabled(annotation_config):
            expected_schema = (
                "schemas/cadengbench_p_functional_edit_candidate_output_v2.schema.json"
            )
            missing_mappings = sorted(
                role
                for role in FUNCTIONAL_EDIT_V2_GENERATOR_ROLES
                if role_schemas.get(role) != expected_schema
            )
            if missing_mappings:
                raise ValueError(
                    "functional_edit_intent.v2 requires every generator role to use "
                    + expected_schema
                    + ": "
                    + ", ".join(missing_mappings)
                )
            critic_schemas = annotation_config.get("critic_role_output_schemas")
            if not isinstance(critic_schemas, dict):
                raise ValueError(
                    "functional_edit_intent.v2 requires annotation.critic_role_output_schemas"
                )
            missing_critic_mappings = sorted(
                role
                for role in FUNCTIONAL_EDIT_V2_CRITIC_ROLES
                if critic_schemas.get(role) != expected_schema
            )
            if missing_critic_mappings:
                raise ValueError(
                    "functional_edit_intent.v2 requires every critic role to use "
                    + expected_schema
                    + ": "
                    + ", ".join(missing_critic_mappings)
                )
            prompt_assets = load_functional_edit_prompt_assets(
                repo_root, annotation_config
            )
            load_functional_edit_execution_overlay(
                repo_root, annotation_config, prompt_assets
            )
        else:
            if annotation_role_set_version(annotation_config) != ROLE_SET_FUNCTIONAL_EDIT_INTENT_V1:
                raise ValueError("unsupported functional edit role set")
            expected_schema = (
                "schemas/cadengbench_p_functional_edit_candidate_output_v1.schema.json"
            )
            if role_schemas.get("functional_edit_author") != expected_schema:
                raise ValueError(
                    "functional_edit_intent.v1 requires functional_edit_author to use "
                    + expected_schema
                )
            load_functional_edit_authoring_policy(repo_root, annotation_config)
        schema_path = resolve_repo_path(repo_root, expected_schema)
        if not schema_path.is_file():
            raise FileNotFoundError(f"Missing functional edit candidate schema: {schema_path}")
    required = ("schema_version", "dataset_version", "run_id", "output_root", "stages", "items")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"Pipeline config is missing: {', '.join(missing)}")
    items = tuple(ItemConfig.from_dict(value) for value in raw["items"])
    item_ids = [item.item_id for item in items]
    if len(item_ids) != len(set(item_ids)):
        raise ValueError("Pipeline item IDs must be unique")
    for item in items:
        input_dir = resolve_repo_path(repo_root, item.input_dir)
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Missing source directory for {item.item_id}: {input_dir}")
        for name in (item.canonical_step, item.native_history):
            if not (input_dir / name).is_file():
                raise FileNotFoundError(f"Missing source artifact for {item.item_id}: {input_dir / name}")
        expected_hashes = item.extra.get("artifact_hashes") or {}
        source_preview = item.extra.get("source_preview")
        known_paths: dict[str, Path | None] = {
            "canonical_step": input_dir / item.canonical_step,
            "native_history": input_dir / item.native_history,
            "source_row": input_dir / "source_row.json",
            "generated_replay_code": input_dir / "generated_from_futurecad_json.cadquery.py",
            "native_replay_step": input_dir / "replayed_from_fusion_json.step",
            "native_replay_report": input_dir / "fusion360_native_replay_report.json",
            "occ_reconstruction_step": input_dir / OCC_RECONSTRUCTION_STEP_FILENAME,
            "occ_reconstruction_report": input_dir / OCC_RECONSTRUCTION_REPORT_FILENAME,
            "edit_binding_qualification": input_dir / "edit_binding_qualification.json",
            "admission_qualification": input_dir / "admission_qualification.json",
            "source_preview": (
                input_dir / source_preview
                if isinstance(source_preview, str) and source_preview
                else next(iter(sorted(input_dir.glob("*.png"))), None)
            ),
        }
        for role, expected in expected_hashes.items():
            artifact = known_paths.get(role)
            if artifact is None or not artifact.is_file():
                raise FileNotFoundError(
                    f"Configured artifact hash has no matching file for {item.item_id}: {role}"
                )
            actual = sha256_file(artifact)
            if actual != expected:
                raise ValueError(
                    f"Source artifact hash mismatch for {item.item_id}/{role}: "
                    f"expected {expected}, got {actual}"
                )
    return PipelineConfig(
        path=config_path,
        repo_root=repo_root,
        schema_version=str(raw["schema_version"]),
        dataset_version=str(raw["dataset_version"]),
        run_id=str(raw["run_id"]),
        output_root_value=str(raw["output_root"]),
        stages=tuple(raw["stages"]),
        items=items,
        rendering=dict(raw.get("rendering") or {}),
        annotation=dict(raw.get("annotation") or {}),
        manufacturing=dict(raw.get("manufacturing") or {}),
        completion=dict(raw.get("completion") or {}),
        raw=raw,
    )
