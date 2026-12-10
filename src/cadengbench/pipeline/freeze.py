"""Immutable pilot item and aggregate release manifests."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import ItemConfig, PipelineConfig
from .io import (
    canonical_json_bytes,
    executable_versions,
    hash_records,
    read_json,
    relative_posix,
    sha256_file,
    sha256_json,
    utc_now,
    write_json,
)
from .item import load_item


ARCHIVE_PATH_PARTS = frozenset({"archive", "archives", "archived", "attempt", "attempts"})
INLINE_RELEASE_ITEM_LIMIT = 1000
CONTACT_SHEET_ITEM_LIMIT = 30
DATASET_CARD_ITEM_LIMIT = 100
INLINE_CONSTRUCTION_STATE_LIMIT = 2000


def _write_hash_manifest(
    paths: Any,
    output: Path,
    root: Path,
    *,
    inline: bool,
) -> tuple[int, list[dict[str, Any]] | None]:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    temporary_path = Path(temporary.name)
    temporary.close()
    records = [] if inline else None
    count = 0
    try:
        with temporary_path.open("wb") as handle:
            for path in paths:
                if not path.is_file():
                    raise RuntimeError(
                        f"Required construction-state artifact is missing: {path}"
                    )
                record = {
                    "path": relative_posix(path, root),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
                handle.write(canonical_json_bytes(record))
                count += 1
                if records is not None:
                    records.append(record)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return count, records


def _artifact_classification(path: Path, item_root: Path) -> str:
    relative = path.relative_to(item_root)
    archive_path = any(
        part.lower() in ARCHIVE_PATH_PARTS
        or part.lower().startswith(("archive_", "archive-", "attempt_", "attempt-"))
        for part in relative.parts[:-1]
    )
    return "archive" if archive_path else "canonical"


def _item_artifact_record(
    config: PipelineConfig,
    item: ItemConfig,
    item_root: Path,
    path: Path,
) -> dict[str, Any]:
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if before_identity != after_identity:
        raise RuntimeError(f"Item artifact changed while freezing {item.item_id}: {path}")
    return {
        "path": relative_posix(path, config.repo_root),
        "sha256": digest,
        "bytes": after.st_size,
        "classification": _artifact_classification(path, item_root),
    }


def _item_artifact_manifest(config: PipelineConfig, item: ItemConfig) -> list[dict[str, Any]]:
    item_root = config.output_root / "items" / item.item_id
    if not item_root.is_dir():
        raise RuntimeError(f"Cannot freeze missing item directory: {item.item_id}")
    candidates = sorted(item_root.rglob("*"), key=lambda path: path.as_posix())
    for candidate in candidates:
        if candidate.is_symlink():
            raise RuntimeError(
                f"Cannot freeze symlinked item artifact for {item.item_id}: {candidate}"
            )
        if not candidate.is_file() and not candidate.is_dir():
            raise RuntimeError(
                f"Cannot freeze unsupported item entry for {item.item_id}: {candidate}"
            )
    files = [candidate for candidate in candidates if candidate.is_file()]
    manifest = [_item_artifact_record(config, item, item_root, path) for path in files]
    current_files = sorted(
        (path for path in item_root.rglob("*") if path.is_file()),
        key=lambda path: path.as_posix(),
    )
    if files != current_files:
        raise RuntimeError(f"Item tree changed while freezing {item.item_id}")
    return manifest


def _artifact_summary(manifest: list[dict[str, Any]]) -> dict[str, Any]:
    canonical = [record for record in manifest if record["classification"] == "canonical"]
    archive = [record for record in manifest if record["classification"] == "archive"]
    return {
        "artifact_count": len(manifest),
        "artifact_bytes": sum(record["bytes"] for record in manifest),
        "canonical_artifact_count": len(canonical),
        "canonical_artifact_bytes": sum(record["bytes"] for record in canonical),
        "archive_artifact_count": len(archive),
        "archive_artifact_bytes": sum(record["bytes"] for record in archive),
        "artifact_tree_sha256": sha256_json(manifest),
    }


def _assert_ready_quality(config: PipelineConfig, item: ItemConfig) -> Path:
    quality_path = (
        config.output_root / "items" / item.item_id / "quality" / "quality_report.json"
    )
    if not quality_path.is_file():
        raise RuntimeError(f"Cannot freeze item without quality report: {item.item_id}")
    quality = read_json(quality_path)
    if not isinstance(quality, dict):
        raise RuntimeError(f"Cannot freeze malformed quality report: {item.item_id}")
    if quality.get("status") != "ready":
        raise RuntimeError(f"Cannot freeze non-ready item {item.item_id}")
    _assert_certification_evidence(config, item, quality)
    return quality_path


def _assert_certification_evidence(
    config: PipelineConfig,
    item: ItemConfig,
    quality: dict[str, Any],
) -> None:
    certification_root = (
        config.output_root
        / "items"
        / item.item_id
        / "quality"
        / "evaluator_certification"
    )
    functional_path = certification_root / "functional_edit" / "certification.json"
    gates = quality.get("gates")
    functional_gate = next(
        (
            gate
            for gate in gates or []
            if isinstance(gate, dict)
            and gate.get("gate_id") == "functional_edit_evaluator"
        ),
        None,
    )
    details = (
        functional_gate.get("details")
        if isinstance(functional_gate, dict)
        and isinstance(functional_gate.get("details"), dict)
        else {}
    )
    required = details.get("required") is True
    if required and functional_gate.get("status") != "ok":
        raise RuntimeError(
            f"Cannot freeze item with an unsuccessful functional certification gate: {item.item_id}"
        )
    discovered = (
        sorted(certification_root.rglob("certification.json"))
        if certification_root.is_dir()
        else []
    )
    unexpected = [path for path in discovered if path.resolve() != functional_path.resolve()]
    if unexpected:
        raise RuntimeError(
            f"Cannot freeze unknown evaluator certification for {item.item_id}: "
            + ", ".join(path.as_posix() for path in unexpected)
        )
    if required and not functional_path.is_file():
        raise RuntimeError(
            f"Cannot freeze item without functional evaluator certification: {item.item_id}"
        )
    if not functional_path.is_file():
        return

    from cadengbench.evaluation import validate_functional_edit_certification

    record = read_json(functional_path)
    if not isinstance(record, dict):
        raise RuntimeError(
            f"Cannot freeze malformed functional certification: {item.item_id}"
        )
    try:
        validate_functional_edit_certification(record, repo_root=config.repo_root)
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot freeze invalid functional certification for {item.item_id}: {exc}"
        ) from exc
    if (
        record.get("status") != "passed"
        or record.get("item_id") != item.item_id
        or record.get("source_key") != item.source_key
        or record.get("llm_judge_used") is not False
    ):
        raise RuntimeError(
            f"Cannot freeze unpassed functional certification: {item.item_id}"
        )
    if details:
        expected_file_hash = details.get("certification_sha256")
        if (
            expected_file_hash is not None
            and expected_file_hash != sha256_file(functional_path)
        ):
            raise RuntimeError(
                f"Functional certification differs from quality report: {item.item_id}"
            )
        expected_implementation = details.get("implementation_manifest_sha256")
        if (
            expected_implementation is not None
            and expected_implementation
            != (record.get("implementation") or {}).get("manifest_sha256")
        ):
            raise RuntimeError(
                f"Functional implementation differs from quality report: {item.item_id}"
            )


def _verify_frozen_item(
    config: PipelineConfig,
    item: ItemConfig,
    record: dict[str, Any],
) -> None:
    _assert_ready_quality(config, item)
    manifest = _item_artifact_manifest(config, item)
    summary = _artifact_summary(manifest)
    package = load_item(config, item)
    item_path = config.output_root / "items" / item.item_id / "item.json"
    quality_path = (
        config.output_root / "items" / item.item_id / "quality" / "quality_report.json"
    )
    expected_root = relative_posix(
        config.output_root / "items" / item.item_id,
        config.repo_root,
    )
    manifest_by_path = {artifact["path"]: artifact for artifact in manifest}
    item_record = manifest_by_path[relative_posix(item_path, config.repo_root)]
    quality_record = manifest_by_path[relative_posix(quality_path, config.repo_root)]
    expected_identity = {
        "item_id": item.item_id,
        "source_key": item.source_key,
        "source_record_id": item.source_record_id,
        "item_path": item_record["path"],
        "item_sha256": item_record["sha256"],
        "quality_path": quality_record["path"],
        "quality_sha256": quality_record["sha256"],
        "contract_version": package["multimodal_annotation_package"]["contract_version"],
    }
    if any(record.get(key) != value for key, value in expected_identity.items()):
        raise RuntimeError(f"Frozen item identity is stale: {item.item_id}")
    if (
        record.get("artifact_root") != expected_root
        or record.get("artifact_manifest") != manifest
    ):
        raise RuntimeError(f"Frozen item artifact tree is stale: {item.item_id}")
    if any(record.get(key) != value for key, value in summary.items()):
        raise RuntimeError(f"Frozen item artifact summary is stale: {item.item_id}")


def freeze_item(config: PipelineConfig, item: ItemConfig) -> list[Path]:
    item_root = config.output_root / "items" / item.item_id
    item_json = config.output_root / "items" / item.item_id / "item.json"
    quality_path = _assert_ready_quality(config, item)
    package = load_item(config, item)
    artifact_manifest = _item_artifact_manifest(config, item)
    artifact_summary = _artifact_summary(artifact_manifest)
    manifest_by_path = {artifact["path"]: artifact for artifact in artifact_manifest}
    item_record = manifest_by_path[relative_posix(item_json, config.repo_root)]
    quality_record = manifest_by_path[relative_posix(quality_path, config.repo_root)]
    record = {
        "schema_version": "cadengbench-p.release-item.v1",
        "item_id": item.item_id,
        "source_key": item.source_key,
        "source_record_id": item.source_record_id,
        "item_path": item_record["path"],
        "item_sha256": item_record["sha256"],
        "quality_path": quality_record["path"],
        "quality_sha256": quality_record["sha256"],
        "contract_version": package["multimodal_annotation_package"]["contract_version"],
        "artifact_root": relative_posix(item_root, config.repo_root),
        "artifact_manifest": artifact_manifest,
        **artifact_summary,
    }
    output = config.output_root / "release" / "items" / f"{item.item_id}.json"
    if output.is_file():
        existing = read_json(output)
        _verify_frozen_item(config, item, existing)
        if existing != record:
            raise RuntimeError(
                f"write-once frozen item differs from current artifacts: {item.item_id}"
            )
    else:
        write_json(output, record)
    return [output]


def aggregate_release(config: PipelineConfig) -> list[Path]:
    release_root = config.output_root / "release"
    release_root.mkdir(parents=True, exist_ok=True)
    manifest_path = release_root / "manifest.jsonl"
    summary_manifest_path = release_root / "item_artifact_summaries.jsonl"
    construction_state_path = release_root / "construction_state_manifest.jsonl"
    release_path = release_root / "release.json"
    summary_path = release_root / "README.md"
    contact_sheet_path = release_root / "pilot_contact_sheet.png"
    if config.is_completion_profile and release_path.is_file():
        existing = read_json(release_path)
        if existing.get("dataset_version") != config.dataset_version:
            raise RuntimeError("existing release belongs to a different dataset version")
        for item in config.items:
            _verify_frozen_item(
                config,
                item,
                read_json(release_root / "items" / f"{item.item_id}.json"),
            )
        expected_hashes = (
            (manifest_path, existing["manifest_sha256"]),
            (summary_manifest_path, existing["item_artifact_summary_manifest"]["sha256"]),
            (construction_state_path, existing["construction_state_manifest_artifact"]["sha256"]),
            (summary_path, existing["dataset_card"]["sha256"]),
            (contact_sheet_path, existing["pilot_contact_sheet"]["sha256"]),
        )
        for path, digest in expected_hashes:
            if not path.is_file() or sha256_file(path) != digest:
                raise RuntimeError(f"existing release artifact is missing or changed: {path}")
        return [
            manifest_path,
            summary_manifest_path,
            construction_state_path,
            release_path,
            summary_path,
            contact_sheet_path,
        ]
    inline_records: list[dict[str, Any]] | None = (
        [] if len(config.items) <= INLINE_RELEASE_ITEM_LIMIT else None
    )
    inline_summaries: list[dict[str, Any]] | None = (
        [] if inline_records is not None else None
    )
    totals = {
        "item_count": 0,
        "artifact_count": 0,
        "artifact_bytes": 0,
        "canonical_artifact_count": 0,
        "canonical_artifact_bytes": 0,
        "archive_artifact_count": 0,
        "archive_artifact_bytes": 0,
    }
    source_counts: dict[str, int] = {}
    manifest_temp = tempfile.NamedTemporaryFile(dir=release_root, delete=False)
    summary_temp = tempfile.NamedTemporaryFile(dir=release_root, delete=False)
    manifest_temp_path = Path(manifest_temp.name)
    summary_temp_path = Path(summary_temp.name)
    manifest_temp.close()
    summary_temp.close()
    try:
        with manifest_temp_path.open("wb") as manifest_handle, summary_temp_path.open(
            "wb"
        ) as summary_handle:
            for item in config.items:
                path = release_root / "items" / f"{item.item_id}.json"
                if not path.exists():
                    raise RuntimeError(f"Missing frozen item record: {item.item_id}")
                record = read_json(path)
                _verify_frozen_item(config, item, record)
                manifest_handle.write(canonical_json_bytes(record))
                source_counts[record["source_key"]] = (
                    source_counts.get(record["source_key"], 0) + 1
                )
                summary = {
                    "item_id": record["item_id"],
                    "artifact_count": record["artifact_count"],
                    "artifact_bytes": record["artifact_bytes"],
                    "canonical_artifact_count": record["canonical_artifact_count"],
                    "canonical_artifact_bytes": record["canonical_artifact_bytes"],
                    "archive_artifact_count": record["archive_artifact_count"],
                    "archive_artifact_bytes": record["archive_artifact_bytes"],
                    "artifact_tree_sha256": record["artifact_tree_sha256"],
                }
                summary_handle.write(canonical_json_bytes(summary))
                totals["item_count"] += 1
                for key in (
                    "artifact_count",
                    "artifact_bytes",
                    "canonical_artifact_count",
                    "canonical_artifact_bytes",
                    "archive_artifact_count",
                    "archive_artifact_bytes",
                ):
                    totals[key] += summary[key]
                if inline_records is not None and inline_summaries is not None:
                    inline_records.append(record)
                    inline_summaries.append(summary)
            manifest_handle.flush()
            summary_handle.flush()
            os.fsync(manifest_handle.fileno())
            os.fsync(summary_handle.fileno())
        os.replace(manifest_temp_path, manifest_path)
        os.replace(summary_temp_path, summary_manifest_path)
    finally:
        for temporary in (manifest_temp_path, summary_temp_path):
            if temporary.exists():
                temporary.unlink()
    _pilot_contact_sheet(config, contact_sheet_path)
    _write_release_readme(config, len(config.items), summary_path)
    implementation_paths = sorted(
        (config.repo_root / "src" / "cadengbench").rglob("*.py")
    )
    implementation_paths.extend(
        sorted((config.repo_root / "schemas").glob("cadengbench_p_*_v*.schema.json"))
    )
    implementation_paths.extend(
        [
            config.path,
            config.repo_root / "pyproject.toml",
            config.repo_root / config.manufacturing["profile_catalog"],
            config.repo_root / "scripts" / "datasets" / "build_cadengbench_p_v1.py",
            config.repo_root / "scripts" / "datasets" / "build_cadengbench_p_v2_config.py",
            config.repo_root / "scripts" / "datasets" / "generate_cadengbench_p_completion_catalog.py",
            config.repo_root / "scripts" / "datasets" / "archive_annotation_bundle_inputs.py",
        ]
    )
    implementation_paths.extend(
        sorted(
            path
            for path in (config.repo_root / "hpc" / "slurm").rglob("*")
            if path.is_file() and path.name != ".env"
        )
    )
    implementation_paths.extend(
        sorted((config.repo_root / "configs" / "annotation").glob("*.json"))
    )
    implementation_paths = sorted(
        set(implementation_paths), key=lambda path: path.as_posix()
    )
    implementation_manifest = hash_records(implementation_paths, config.repo_root)
    state_integrity_path = config.output_root / "run" / "reports" / "state_integrity.json"
    if not state_integrity_path.is_file():
        raise RuntimeError("State integrity report is required before release aggregation")
    state_integrity = read_json(state_integrity_path)
    if (
        state_integrity.get("status") != "verified"
        or state_integrity.get("run_id") != config.run_id
        or state_integrity.get("config_sha256") != config.lock_sha256
    ):
        raise RuntimeError("State integrity report is not verified")
    def construction_state_paths() -> Any:
        for stage in config.stages:
            for item in config.items:
                yield (
                    config.output_root
                    / "state"
                    / stage
                    / item.item_id
                    / "_SUCCESS.json"
                )
        for path in (
            config.output_root / "run" / "locked_config.json",
            config.output_root / "run" / "locked_config.lock",
            config.output_root / "run" / "shard_plan.json",
            state_integrity_path,
        ):
            yield path
        for index, item in enumerate(config.items):
            yield config.output_root / "run" / "shards" / f"shard-{index:06d}.json"
            for stage in config.stages:
                yield (
                    config.output_root
                    / "run"
                    / "stages"
                    / stage
                    / f"{item.item_id}.json"
                )
        for phase in ("generator", "critic"):
            yield config.output_root / "annotation_exchange" / f"{phase}_requests.jsonl"

    expected_state_count = len(config.items) * (len(config.stages) * 2 + 1) + 6
    construction_state_count, construction_state_manifest = _write_hash_manifest(
        construction_state_paths(),
        construction_state_path,
        config.repo_root,
        inline=expected_state_count <= INLINE_CONSTRUCTION_STATE_LIMIT,
    )
    if construction_state_count != expected_state_count:
        raise RuntimeError(
            "Construction-state manifest count mismatch: "
            f"{construction_state_count} != {expected_state_count}"
        )
    item_artifact_summaries = inline_summaries or []
    item_artifact_totals = {
        **totals,
        "artifact_tree_sha256": (
            sha256_json(item_artifact_summaries)
            if inline_summaries is not None
            else sha256_file(summary_manifest_path)
        ),
    }
    release = {
        "schema_version": "cadengbench-p.release.v1",
        "dataset_version": config.dataset_version,
        "run_id": config.run_id,
        "frozen_at": utc_now(),
        "config_sha256": config.config_sha256,
        "implementation_manifest": implementation_manifest,
        "implementation_sha256": sha256_json(implementation_manifest),
        "construction_state_manifest": construction_state_manifest or [],
        "construction_state_inlined": construction_state_manifest is not None,
        "construction_state_file_count": construction_state_count,
        "construction_state_manifest_artifact": {
            "path": relative_posix(construction_state_path, config.repo_root),
            "sha256": sha256_file(construction_state_path),
        },
        "construction_state_sha256": (
            sha256_json(construction_state_manifest)
            if construction_state_manifest is not None
            else sha256_file(construction_state_path)
        ),
        "environment": executable_versions(),
        "item_count": len(config.items),
        "item_artifact_summaries": item_artifact_summaries,
        "item_artifact_summaries_inlined": inline_summaries is not None,
        "item_artifact_summary_manifest": {
            "path": relative_posix(summary_manifest_path, config.repo_root),
            "sha256": sha256_file(summary_manifest_path),
        },
        "item_artifact_totals": item_artifact_totals,
        "source_counts": dict(sorted(source_counts.items())),
        "manifest_path": relative_posix(manifest_path, config.repo_root),
        "manifest_sha256": sha256_file(manifest_path),
        "pilot_contact_sheet": {
            "path": relative_posix(contact_sheet_path, config.repo_root),
            "sha256": sha256_file(contact_sheet_path),
        },
        "dataset_card": {
            "path": relative_posix(summary_path, config.repo_root),
            "sha256": sha256_file(summary_path),
        },
        "items": inline_records or [],
        "items_inlined": inline_records is not None,
        "release_boundary": {
            "dataset_items_only": True,
            "benchmark_evaluators_included": False,
            "qa_items_included": False,
            "llm_judge_labels_included": False,
            "cam_artifacts_included": False,
        },
    }
    write_json(release_path, release)
    return [
        manifest_path,
        summary_manifest_path,
        construction_state_path,
        release_path,
        summary_path,
        contact_sheet_path,
    ]


def _write_release_readme(
    config: PipelineConfig, item_count: int, output: Path
) -> None:
    from .io import write_text

    lines = [
        "# CADEngBench-P " + ("V2 Completion Pilot Release" if config.is_completion_profile else "V1 Pilot Release"),
        "",
        f"- Dataset version: `{config.dataset_version}`",
        f"- Items: `{item_count}`",
        "- Scope: synchronized dataset-construction artifacts only.",
        "- Excluded: benchmark evaluators, QA pairs, LLM-judge labels, model scores, and CAM artifacts.",
        "",
        "## Item inventory",
        "",
        "| Item | Source | Bodies | Faces | Edges | Ops | Params | Edit evidence | Process context | Claims |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for item in config.items[:DATASET_CARD_ITEM_LIMIT]:
        package = load_item(config, item)["multimodal_annotation_package"]
        facts = package["deterministic_fact_packet"]["value"]
        topology = facts["topology_summary"]
        edits = package["parametric_edit_annotations"]["value"]
        manufacturing = package["material_process_annotations"]["value"]
        ledger = package["claim_ledger"]["value"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{item.item_id}`",
                    item.source_dataset,
                    str(facts["body_count"]),
                    str(topology["face_count"]),
                    str(topology["edge_count"]),
                    str(len(facts["operation_sequence"])),
                    str(len(facts["parameter_table"])),
                    f"`{edits['replay_evidence']['status']}`",
                    f"`{manufacturing['process_profile']['process_family']}`",
                    str(ledger["summary"]["candidate_count"]),
                ]
            )
            + " |"
        )
    if len(config.items) > DATASET_CARD_ITEM_LIMIT:
        lines.append(
            f"| ... | {len(config.items) - DATASET_CARD_ITEM_LIMIT} additional items are in `manifest.jsonl` |  |  |  |  |  |  |  |  |"
        )
    lines.extend(
        [
            "",
            "## Synchronized item contents",
            "",
            "Every `item.json` uses `schemas/cadengbench_p_item_"
            + ("v2" if config.is_completion_profile else "v1")
            + ".schema.json` and links hashed source artifacts, deterministic facts, stable feature/face/edge/parameter IDs, canonical multiview renders, exact OCCT hidden-line assets, parametric edit bindings, manufacturing context, isolated agent candidates and critiques, a deterministic claim ledger, and a quality report.",
            "",
            "## Authority boundary",
            "",
            "LLM/VLM outputs remain model-origin candidates. Agreement and confidence never promote truth. Promotion is limited to frozen deterministic predicates checked against source or geometry facts. Materials, process thresholds, standards compliance, and continuous parameter ranges remain null or unverified when the pilot lacks applicable evidence.",
            "",
            "## Known source boundaries",
            "",
            "- BenchCAD items have executable native CadQuery replay; the ISO 7089 text is retained as a source label, not a compliance verdict.",
            "- Fusion items retain native JSON parameter/constraint bindings, but no lossless local Fusion replay is claimed.",
            "- FutureCAD items retain native feature-history JSON; generated CadQuery/STEP are explicitly labeled conversion proxies and are not scoring authority.",
            "- The FutureCAD redistribution license still requires manual review before any public release.",
            "",
        ]
    )
    write_text(output, "\n".join(lines))


def _pilot_contact_sheet(config: PipelineConfig, output: Path) -> None:
    columns = 3
    cell_size = 440
    label_height = 44
    selected_items = config.items[:CONTACT_SHEET_ITEM_LIMIT]
    rows = (len(selected_items) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_size, rows * (cell_size + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    for index, item in enumerate(selected_items):
        package = load_item(config, item)["multimodal_annotation_package"]
        manifest = package["visual_asset_manifest"]["value"]
        iso_view = next(
            record
            for record in manifest["core_views"]
            if record["view_id"] == "iso_front_right_top"
        )
        source = config.repo_root / iso_view["render_modes"]["shaded"]["path"]
        with Image.open(source) as image:
            image = image.convert("RGB")
            image.thumbnail((cell_size - 24, cell_size - 24), Image.Resampling.LANCZOS)
            column = index % columns
            row = index // columns
            x = column * cell_size + (cell_size - image.width) // 2
            y = row * (cell_size + label_height) + (cell_size - image.height) // 2
            sheet.paste(image, (x, y))
            draw.text(
                (column * cell_size + 12, row * (cell_size + label_height) + cell_size + 8),
                f"{item.item_id}  |  {item.source_dataset}",
                fill=(24, 31, 36),
                font=font,
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format="PNG", optimize=False)
