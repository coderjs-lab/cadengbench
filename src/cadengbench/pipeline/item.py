"""Synchronized CADEngBench-P item package helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import ItemConfig, PipelineConfig
from .io import read_json, sha256_file, utc_now, write_json
from .prompts import functional_edit_authoring_enabled


MISSING_STATUSES = {
    "available",
    "source_absent",
    "unsupported",
    "not_applicable",
    "ambiguous",
    "license_blocked",
    "generation_failed",
    "needs_verification",
}

AUTHORITIES = {
    "S0_source_explicit",
    "D1_deterministic_geometry",
    "D2_verified_replay",
    "E3_authoritative_external",
    "M4_multi_model_candidate",
    "M5_model_candidate",
    "R6_rejected",
}

PACKAGE_BLOCKS = (
    "contract_version",
    "item_id",
    "source_identity",
    "canonical_frame",
    "deterministic_fact_packet",
    "visual_asset_manifest",
    "feature_grounding",
    "text_annotations",
    "parametric_edit_annotations",
    "material_process_annotations",
    "claim_ledger",
    "annotation_runs",
    "conflict_records",
    "quality_report",
)

COMPLETION_PACKAGE_BLOCKS = (
    "functional_edit_contract",
    "edit_target_oracle",
    "manufacturing_contract",
    "feature_lineage",
    "completion_record",
)


def unavailable(status: str = "source_absent", note: str | None = None) -> dict[str, Any]:
    if status not in MISSING_STATUSES:
        raise ValueError(f"Unknown availability status: {status}")
    return {"availability": status, "authority": None, "value": None, "note": note}


def available(value: Any, authority: str, evidence_refs: list[str] | None = None) -> dict[str, Any]:
    if authority not in AUTHORITIES:
        raise ValueError(f"Unknown authority: {authority}")
    return {
        "availability": "available",
        "authority": authority,
        "value": value,
        "evidence_refs": evidence_refs or [],
    }


def item_dir(config: PipelineConfig, item: ItemConfig) -> Path:
    return config.output_root / "items" / item.item_id


def item_path(config: PipelineConfig, item: ItemConfig) -> Path:
    return item_dir(config, item) / "item.json"


def new_item_package(config: PipelineConfig, item: ItemConfig, source_identity: dict[str, Any]) -> dict[str, Any]:
    scale_to_mm = float(item.extra.get("unit_scale_to_mm", 1.0))
    frame = {
        "source_frame_id": f"{item.source_key}:native",
        "authority": "source_native",
        "origin": [0.0, 0.0, 0.0],
        "x_axis": [1.0, 0.0, 0.0],
        "y_axis": [0.0, 1.0, 0.0],
        "z_axis": [0.0, 0.0, 1.0],
        "handedness": "right",
        "source_units": item.extra.get("source_units", "mm"),
        "canonical_units": "mm",
        "source_to_canonical_transform": [
            [scale_to_mm, 0.0, 0.0, 0.0],
            [0.0, scale_to_mm, 0.0, 0.0],
            [0.0, 0.0, scale_to_mm, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "orientation_method": "preserve_source_axes_with_declared_unit_scale",
        "ambiguity_class": item.extra.get("orientation_ambiguity", "not_assessed"),
        "transform_hash": None,
    }
    package = {
        "contract_version": config.schema_version,
        "item_id": item.item_id,
        "source_identity": source_identity,
        "canonical_frame": frame,
        "deterministic_fact_packet": unavailable("generation_failed", "facts stage not run"),
        "visual_asset_manifest": unavailable("generation_failed", "render stage not run"),
        "feature_grounding": unavailable("generation_failed", "facts stage not run"),
        "text_annotations": unavailable("generation_failed", "annotation stage not run"),
        "parametric_edit_annotations": unavailable("generation_failed", "edits stage not run"),
        "material_process_annotations": unavailable(
            "generation_failed", "manufacturing stage not run"
        ),
        "claim_ledger": unavailable("generation_failed", "promotion stage not run"),
        "annotation_runs": [],
        "conflict_records": [],
        "quality_report": unavailable("generation_failed", "validation stage not run"),
    }
    if config.is_completion_profile:
        package.update(
            {
                "functional_edit_contract": unavailable(
                    "generation_failed", "completion stage not run"
                ),
                "edit_target_oracle": unavailable(
                    "generation_failed", "completion stage not run"
                ),
                "manufacturing_contract": unavailable(
                    "generation_failed", "completion stage not run"
                ),
                "feature_lineage": unavailable(
                    "generation_failed", "completion stage not run"
                ),
                "completion_record": unavailable(
                    "generation_failed", "completion stage not run"
                ),
            }
        )
        if functional_edit_authoring_enabled(config.annotation):
            package["functional_edit_candidates"] = unavailable(
                "generation_failed", "functional edit authoring has not run"
            )
    frame["transform_hash"] = sha256_file_from_value(frame["source_to_canonical_transform"])
    return {
        "schema_version": config.schema_version,
        "dataset_version": config.dataset_version,
        "run_id": config.run_id,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "multimodal_annotation_package": package,
    }


def sha256_file_from_value(value: Any) -> str:
    from .io import sha256_json

    return sha256_json(value)


def load_item(config: PipelineConfig, item: ItemConfig) -> dict[str, Any]:
    return read_json(item_path(config, item))


def save_item(config: PipelineConfig, item: ItemConfig, package: dict[str, Any]) -> Path:
    package["updated_at"] = utc_now()
    path = item_path(config, item)
    write_json(path, package)
    return path


def artifact_pointer(path: Path, config: PipelineConfig) -> dict[str, Any]:
    return {
        "path": path.relative_to(config.repo_root).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def assert_synchronized_package(value: dict[str, Any]) -> None:
    package = value.get("multimodal_annotation_package")
    if not isinstance(package, dict):
        raise ValueError("Missing multimodal_annotation_package")
    expected = PACKAGE_BLOCKS
    if value.get("schema_version") == "cadengbench-p.multimodal-annotation.v2":
        expected = (*expected, *COMPLETION_PACKAGE_BLOCKS)
    missing = [block for block in expected if block not in package]
    if missing:
        raise ValueError(f"Item package missing synchronized blocks: {', '.join(missing)}")
