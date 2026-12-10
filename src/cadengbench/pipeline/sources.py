"""Source ingestion without reinterpretation of native authority."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from cadengbench.fusion360 import (
    OCC_RECONSTRUCTION_REPORT_FILENAME,
    OCC_RECONSTRUCTION_STEP_FILENAME,
)
from .cadexec import shape_stats
from .config import ItemConfig, PipelineConfig
from .io import (
    artifact_record,
    hash_records,
    read_json,
    relative_posix,
    sha256_file,
    sha256_json,
    utc_now,
    write_json,
)
from .item import new_item_package, save_item


SOURCE_AUTHORITY = "S0_source_explicit"
DETERMINISTIC_GEOMETRY_AUTHORITY = "D1_deterministic_geometry"
VERIFIED_REPLAY_AUTHORITY = "D2_verified_replay"
FUSION_OCC_RECONSTRUCTION_FILENAMES = frozenset(
    {
        OCC_RECONSTRUCTION_STEP_FILENAME,
        OCC_RECONSTRUCTION_REPORT_FILENAME,
    }
)
# Legacy compatibility for already materialized inputs. Current materialization
# never emits these misleading filenames.
LEGACY_COMPATIBILITY_FUSION_RECONSTRUCTION_FILENAMES = frozenset(
    {
        "replayed_from_fusion_json.step",
        "fusion360_native_replay_report.json",
    }
)
FUSION_DERIVED_RECONSTRUCTION_FILENAMES = (
    FUSION_OCC_RECONSTRUCTION_FILENAMES
    | LEGACY_COMPATIBILITY_FUSION_RECONSTRUCTION_FILENAMES
)

CANONICAL_GEOMETRY_AUTHORITIES = {
    "benchcad": VERIFIED_REPLAY_AUTHORITY,
    "fusion360": SOURCE_AUTHORITY,
    "futurecad": DETERMINISTIC_GEOMETRY_AUTHORITY,
}


def futurecad_source_geometry_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Load the legacy FutureCAD adapter only when that source is requested."""

    from cadengbench.futurecad_to_cadquery import (
        futurecad_source_geometry_summary as implementation,
    )

    return implementation(payload)


def compare_generated_to_source_geometry(
    source_summary: dict[str, Any], generated_stats: dict[str, Any]
) -> dict[str, Any]:
    """Lazy compatibility wrapper for historical FutureCAD audits."""

    from cadengbench.futurecad_to_cadquery import (
        compare_generated_to_source_geometry as implementation,
    )

    return implementation(source_summary, generated_stats)


def _canonical_geometry_authority(source_key: str) -> str:
    authority = CANONICAL_GEOMETRY_AUTHORITIES.get(source_key)
    if authority is None:
        raise ValueError(f"Unsupported source adapter: {source_key}")
    return authority


def _artifact_role_and_authority(
    item: ItemConfig,
    path: Path,
    canonical_step: Path,
    native_history: Path,
) -> tuple[str, str]:
    if path.name == "edit_binding_qualification.json":
        return "edit_binding_qualification", VERIFIED_REPLAY_AUTHORITY
    if path.name == "admission_qualification.json":
        return "admission_qualification", VERIFIED_REPLAY_AUTHORITY
    if path == native_history:
        return "native_parametric_history", SOURCE_AUTHORITY
    if path == canonical_step:
        return "canonical_geometry", _canonical_geometry_authority(item.source_key)
    if (
        item.source_key == "fusion360"
        and path.name in FUSION_DERIVED_RECONSTRUCTION_FILENAMES
    ):
        role = (
            "occ_reconstruction_qualification_report"
            if path.suffix.lower() == ".json"
            else "derived_occ_reconstruction_proxy_geometry"
        )
        return role, DETERMINISTIC_GEOMETRY_AUTHORITY
    if item.source_key == "futurecad" and path.suffix.lower() == ".py":
        return "derived_conversion_proxy_code", DETERMINISTIC_GEOMETRY_AUTHORITY
    if item.source_key == "futurecad" and path.suffix.lower() in {".step", ".stp"}:
        return "derived_conversion_proxy_geometry", DETERMINISTIC_GEOMETRY_AUTHORITY
    return "source_artifact", SOURCE_AUTHORITY


def _futurecad_source_to_proxy_geometry_comparison(
    native_history: Path,
    canonical_step: Path,
) -> dict[str, Any]:
    payload = read_json(native_history)
    if not isinstance(payload, dict):
        raise ValueError(f"FutureCAD native history must be a JSON object: {native_history}")
    source_summary = futurecad_source_geometry_summary(payload)
    generated_proxy_stats = shape_stats(canonical_step)
    comparison = compare_generated_to_source_geometry(source_summary, generated_proxy_stats)
    return {
        "comparison_method": "futurecad_source_targets_vs_generated_proxy_shape_stats_v1",
        "authority": DETERMINISTIC_GEOMETRY_AUTHORITY,
        "comparison_scope": "lightweight_source_target_consistency",
        "exact_brep_equivalence": False,
        "note": (
            "This lightweight source-target-to-proxy geometry comparison is not exact "
            "B-Rep equivalence."
        ),
        "source_geometry_summary": source_summary,
        "generated_proxy_shape_stats": generated_proxy_stats,
        "source_geometry_comparison": comparison,
    }


def _package_with_source_identity(
    config: PipelineConfig,
    item: ItemConfig,
    source_identity: dict[str, Any],
) -> dict[str, Any]:
    item_json = config.output_root / "items" / item.item_id / "item.json"
    if not item_json.exists():
        return new_item_package(config, item, source_identity)

    package = read_json(item_json)
    synchronized = package.get("multimodal_annotation_package")
    if not isinstance(synchronized, dict):
        raise RuntimeError(f"Existing item package is not synchronized: {item_json}")
    if synchronized.get("item_id") != item.item_id:
        raise RuntimeError(
            f"Existing item package ID does not match {item.item_id}: "
            f"{synchronized.get('item_id')!r}"
        )
    synchronized["source_identity"] = source_identity
    return package


def ingest_item(config: PipelineConfig, item: ItemConfig) -> list[Path]:
    source_dir = config.repo_root / item.input_dir
    destination = config.output_root / "items" / item.item_id / "source"
    destination.mkdir(parents=True, exist_ok=True)
    expected_names = {path.name for path in source_dir.iterdir() if path.is_file()}
    stale = [
        path
        for path in destination.iterdir()
        if path.is_file()
        and path.name != "provenance.json"
        and path.name not in expected_names
    ]
    if stale:
        raise RuntimeError(
            f"Refusing to remove stale v1 source artifacts for {item.item_id}: "
            + ", ".join(path.name for path in stale)
        )
    copied: list[Path] = []
    for source_path in sorted(source_dir.iterdir(), key=lambda path: path.name):
        if not source_path.is_file():
            continue
        target = destination / source_path.name
        if (
            not target.exists()
            or source_path.stat().st_size != target.stat().st_size
            or sha256_file(source_path) != sha256_file(target)
        ):
            shutil.copy2(source_path, target)
        copied.append(target)

    canonical_step = destination / item.canonical_step
    native_history = destination / item.native_history
    artifacts = []
    for path in copied:
        if (
            item.source_key == "fusion360"
            and path.name in FUSION_DERIVED_RECONSTRUCTION_FILENAMES
        ):
            # The v1 source-identity schema correctly requires every Fusion
            # source artifact to carry S0 authority. OCC reconstruction outputs
            # are derived diagnostics, so they stay outside that source list.
            continue
        role, authority = _artifact_role_and_authority(
            item,
            path,
            canonical_step,
            native_history,
        )
        artifacts.append(
            artifact_record(path, config.repo_root, role=role, authority=authority)
        )

    canonical_geometry_authority = _canonical_geometry_authority(item.source_key)
    source_identity: dict[str, Any] = {
        "source_key": item.source_key,
        "source_dataset": item.source_dataset,
        "source_record_id": item.source_record_id,
        "source_snapshot": item.source_snapshot,
        "source_license": item.source_license,
        "redistribution_status": item.redistribution_status,
        "oracle_authority": item.extra.get("oracle_authority", "native_source"),
        "canonical_geometry_artifact": relative_posix(canonical_step, config.repo_root),
        "canonical_geometry_authority": canonical_geometry_authority,
        "native_history_artifact": relative_posix(native_history, config.repo_root),
        "native_history_authority": SOURCE_AUTHORITY,
        "source_artifacts": artifacts,
        "source_notes": item.extra.get("source_notes", []),
        "ingested_at": utc_now(),
    }
    functional_edit_intent_seed = item.extra.get("functional_edit_intent_seed")
    if functional_edit_intent_seed is not None:
        if not isinstance(functional_edit_intent_seed, dict):
            raise ValueError(
                f"functional_edit_intent_seed for {item.item_id} must be an object"
            )
        # Preserve partner/source wording and evidence pointers verbatim. The
        # functional-edit author can cite it, but cannot promote it by itself.
        source_identity["functional_edit_intent_seed"] = functional_edit_intent_seed
    if item.source_key == "futurecad":
        source_identity["source_to_proxy_geometry_comparison"] = (
            _futurecad_source_to_proxy_geometry_comparison(native_history, canonical_step)
        )
    source_identity["source_identity_hash"] = sha256_json(
        {key: value for key, value in source_identity.items() if key != "ingested_at"}
    )
    provenance_path = destination / "provenance.json"
    write_json(provenance_path, source_identity)
    package = _package_with_source_identity(config, item, source_identity)
    item_json = save_item(config, item, package)
    lock_path = config.output_root / "run" / "locked_config.json"
    lock = {
        "schema_version": "cadengbench.pipeline-config-lock.v1",
        "run_id": config.run_id,
        "config_sha256": config.lock_sha256,
        "source_config_path": relative_posix(config.path, config.repo_root),
        "locked_at": utc_now(),
        "config": config.raw,
    }
    import fcntl

    lock_guard = lock_path.with_suffix(".lock")
    lock_guard.parent.mkdir(parents=True, exist_ok=True)
    with lock_guard.open("a", encoding="utf-8") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        if lock_path.exists():
            existing = read_json(lock_path)
            if existing.get("config_sha256") != config.lock_sha256:
                raise RuntimeError(
                    "Output root is already locked to a different configuration"
                )
        else:
            write_json(lock_path, lock)
        fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
    return [*copied, provenance_path, item_json, lock_path]


def source_hash_summary(config: PipelineConfig, item: ItemConfig) -> list[dict[str, Any]]:
    source_dir = config.output_root / "items" / item.item_id / "source"
    return hash_records((path for path in source_dir.iterdir() if path.is_file()), config.repo_root)
