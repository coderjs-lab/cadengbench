"""Shared local and Slurm stage runner."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from cadengbench.completion.stage import complete_item
from cadengbench.completion.finalize import seal_completion_release

from .annotations import build_annotation_bundles
from .claims import promote_claims
from .config import ItemConfig, PipelineConfig
from .edits import derive_parametric_edits
from .facts import extract_facts
from .freeze import aggregate_release, freeze_item
from .io import (
    hash_records,
    read_json,
    relative_posix,
    sha256_json,
    utc_now,
    write_json,
    write_text,
)
from .manufacturing import derive_manufacturing
from .rendering import render_item
from .sources import ingest_item
from .state import StageResult, StageState, StageStateError
from .validation import validate_item


STAGE_ORDER = (
    "ingest",
    "facts",
    "render",
    "edits",
    "manufacturing",
    "bundle",
    "promote",
    "validate",
    "freeze",
)

COMPLETION_STAGE_ORDER = (
    "ingest",
    "facts",
    "render",
    "edits",
    "manufacturing",
    "complete",
    "bundle",
    "promote",
    "validate",
    "freeze",
)

ALL_STAGES = tuple(dict.fromkeys((*STAGE_ORDER, *COMPLETION_STAGE_ORDER)))

STAGE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "ingest": (),
    "facts": ("ingest",),
    "render": ("facts",),
    "edits": ("facts",),
    "manufacturing": ("facts",),
    "complete": ("render", "edits", "manufacturing"),
    "bundle": ("render", "edits", "manufacturing"),
    "promote": ("bundle",),
    "validate": ("promote",),
    "freeze": ("validate",),
}

STAGE_VERSIONS = {
    "ingest": "1.2.0",
    "facts": "2.0.0",
    "render": "2.0.0",
    "edits": "2.2.0",
    "manufacturing": "2.0.0",
    "complete": "1.4.0",
    "bundle": "2.0.0",
    "promote": "2.0.0",
    "validate": "2.1.0",
    "freeze": "1.2.0",
}

STAGE_FUNCTIONS: dict[str, Callable[[PipelineConfig, ItemConfig], list[Path]]] = {
    "ingest": ingest_item,
    "facts": extract_facts,
    "render": render_item,
    "edits": derive_parametric_edits,
    "manufacturing": derive_manufacturing,
    "complete": complete_item,
    "bundle": build_annotation_bundles,
    "promote": promote_claims,
    "validate": validate_item,
    "freeze": freeze_item,
}


class PipelineRunner:
    def __init__(self, config: PipelineConfig):
        unknown = [stage for stage in config.stages if stage not in ALL_STAGES]
        if unknown:
            raise ValueError(f"Unknown configured stages: {', '.join(unknown)}")
        self.config = config
        self._external_manifest_cache: dict[Path, dict[str, Any]] = {}
        self._external_manifest_cache_lock = Lock()

    def _cached_external_manifest(self, path: Path) -> dict[str, Any]:
        resolved = path.resolve()
        with self._external_manifest_cache_lock:
            cached = self._external_manifest_cache.get(resolved)
            if cached is not None:
                return cached
            value = read_json(resolved)
            if not isinstance(value, dict):
                raise ValueError(f"External manifest is not an object: {resolved}")
            self._external_manifest_cache[resolved] = value
            return value

    def dependency_markers(self, stage: str, item: ItemConfig) -> list[Path]:
        dependencies = STAGE_DEPENDENCIES[stage]
        if stage == "bundle" and self.config.is_completion_profile:
            dependencies = (*dependencies, "complete")
        return [
            self.config.output_root / "state" / dependency / item.item_id / "_SUCCESS.json"
            for dependency in dependencies
        ]

    def require_dependencies(self, stage: str, item: ItemConfig) -> list[Path]:
        dependencies = STAGE_DEPENDENCIES[stage]
        if stage == "bundle" and self.config.is_completion_profile:
            dependencies = (*dependencies, "complete")
        markers = self.dependency_markers(stage, item)
        errors = []
        for dependency in dependencies:
            state = StageState(
                self.config,
                dependency,
                item,
                STAGE_VERSIONS[dependency],
            )
            try:
                state.require_success()
            except StageStateError as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError(
                f"{stage}/{item.item_id} has unusable dependencies: "
                + "; ".join(errors)
            )
        return markers

    def external_input_paths(self, stage: str, item: ItemConfig) -> list[Path]:
        """Resolve unhashed external inputs so seal-time hashing can be cached."""

        paths: list[Path] = []
        if (
            stage == "edits"
            and item.source_key == "fusion360"
            and (item.extra.get("edit_spec") or {}).get("qualified_edit_replay")
            is True
        ):
            input_root = (self.config.repo_root / item.input_dir).resolve()
            input_root.relative_to(self.config.repo_root.resolve())
            manifest_path = (
                input_root.parents[2] / "fusion_edit_probe_artifact_manifest.json"
            )
            manifest = self._cached_external_manifest(manifest_path)
            entry = (manifest.get("items") or {}).get(item.item_id)
            if not isinstance(entry, dict):
                raise ValueError(
                    f"{item.item_id} is absent from the Fusion probe artifact manifest"
                )
            paths.append(manifest_path)
            for probe in entry.get("probes") or []:
                for artifact in (probe.get("artifacts") or {}).values():
                    path = (self.config.repo_root / str(artifact["path"])).resolve()
                    path.relative_to(self.config.repo_root.resolve())
                    paths.append(path)
        if stage == "complete":
            catalog = (self.config.completion or {}).get("catalog")
            if not isinstance(catalog, str) or not catalog:
                raise ValueError("completion stage lacks a catalog input")
            paths.append((self.config.repo_root / catalog).resolve())
            scenario_catalog = (self.config.completion or {}).get(
                "engineering_scenario_catalog"
            )
            if isinstance(scenario_catalog, str) and scenario_catalog:
                paths.append((self.config.repo_root / scenario_catalog).resolve())
        if stage in {"bundle", "promote"}:
            annotation_root = (
                self.config.output_root / "items" / item.item_id / "annotations"
            )
            paths.extend((annotation_root / "candidates").glob("*.json"))
            if stage == "promote":
                paths.extend((annotation_root / "critics").glob("*.json"))
        return paths

    def external_inputs(self, stage: str, item: ItemConfig) -> list[dict[str, Any]]:
        return hash_records(
            self.external_input_paths(stage, item),
            self.config.repo_root,
        )

    def stage_is_current(self, stage: str, item: ItemConfig) -> bool:
        """Validate a success marker against current inputs and owned outputs."""

        if stage not in STAGE_FUNCTIONS:
            raise ValueError(f"Unknown stage: {stage}")
        try:
            dependencies = self.require_dependencies(stage, item)
        except RuntimeError:
            return False
        state = StageState(self.config, stage, item, STAGE_VERSIONS[stage])
        try:
            input_hash = state.input_hash(
                dependencies,
                self.external_inputs(stage, item),
            )
            return state.is_current(input_hash)
        except StageStateError:
            return False

    def run_stage(
        self,
        stage: str,
        *,
        item: ItemConfig | None = None,
        array_index: int | None = None,
        force: bool = False,
    ) -> list[StageResult]:
        if stage not in STAGE_FUNCTIONS:
            raise ValueError(f"Unknown stage: {stage}")
        seal = (
            self.config.output_root
            / "governance"
            / "v2"
            / "completion_manifest.json"
        )
        if self.config.is_completion_profile and seal.is_file():
            raise RuntimeError(
                "dataset release is sealed; create a new dataset version before running stages"
            )
        if item is not None and array_index is not None:
            raise ValueError("Specify item or array_index, not both")
        if array_index is not None:
            selected = [self.config.item_at(array_index)]
        elif item is not None:
            selected = [item]
        else:
            selected = list(self.config.items)
        results = []
        for selected_item in selected:
            dependency_markers = self.require_dependencies(stage, selected_item)
            state = StageState(
                self.config, stage, selected_item, STAGE_VERSIONS[stage]
            )
            external_inputs = self.external_inputs(stage, selected_item)
            results.append(
                state.execute(
                    STAGE_FUNCTIONS[stage],
                    dependency_markers,
                    force=force,
                    external_inputs=external_inputs,
                )
            )
        self._write_run_log(stage, results)
        return results

    def run(
        self,
        *,
        from_stage: str | None = None,
        through_stage: str | None = None,
        force: bool = False,
    ) -> list[StageResult]:
        stages = list(self.config.stages)
        if from_stage:
            stages = stages[stages.index(from_stage) :]
        if through_stage:
            stages = stages[: stages.index(through_stage) + 1]
        results = []
        for stage in stages:
            results.extend(self.run_stage(stage, force=force))
        if stages and stages[-1] == "freeze":
            self.finalize_release()
        return results

    def reconcile_state(self) -> Path:
        """Repair and verify marker output manifests without replaying stages."""
        records = []
        errors = []
        sealed = (
            self.config.is_completion_profile
            and (
                self.config.output_root
                / "governance"
                / "v2"
                / "completion_manifest.json"
            ).is_file()
        )
        for item in self.config.items:
            for stage in self.config.stages:
                current_state = StageState(
                    self.config,
                    stage,
                    item,
                    STAGE_VERSIONS[stage],
                )
                marker_status = current_state.terminal_status()
                if marker_status != "success":
                    error = f"stage marker state is {marker_status}"
                    errors.append(f"{stage}/{item.item_id}: {error}")
                    records.append(
                        {
                            "stage": stage,
                            "item_id": item.item_id,
                            "status": "error",
                            "stage_version": None,
                            "output_count": 0,
                            "output_hash": None,
                            "errors": [error],
                        }
                    )
                    continue
                state = StageState(
                    self.config,
                    stage,
                    item,
                    STAGE_VERSIONS[stage],
                )
                try:
                    if sealed:
                        reconciled = state.require_success()
                    else:
                        state.require_success(verify_outputs=False)
                        reconciled = state.reconcile_output_manifest()
                    valid, marker_errors = state.verify_recorded_outputs()
                except (OSError, StageStateError, ValueError) as exc:
                    reconciled = {}
                    valid = False
                    marker_errors = [str(exc)]
                records.append(
                    {
                        "stage": stage,
                        "item_id": item.item_id,
                        "status": "verified" if valid else "error",
                        "stage_version": reconciled.get("stage_version"),
                        "output_count": len(reconciled.get("outputs") or []),
                        "output_hash": reconciled.get("output_hash"),
                        "errors": marker_errors,
                    }
                )
                errors.extend(
                    f"{stage}/{item.item_id}: {error}" for error in marker_errors
                )
        body = {
            "schema_version": "cadengbench.pipeline-state-integrity.v1",
            "run_id": self.config.run_id,
            "config_sha256": self.config.lock_sha256,
            "status": "verified" if not errors else "error",
            "marker_count": len(records),
            "expected_marker_count": len(self.config.items) * len(self.config.stages),
            "error_count": len(errors),
            "errors": errors,
            "markers": records,
        }
        path = self.config.output_root / "run" / "reports" / "state_integrity.json"
        if path.is_file():
            existing = read_json(path)
            existing_body = {
                key: value for key, value in existing.items() if key != "generated_at"
            }
        else:
            existing = None
            existing_body = None
        report = (
            existing
            if existing is not None and existing_body == body
            else {**body, "generated_at": utc_now()}
        )
        if existing != report:
            if sealed:
                raise RuntimeError("sealed pipeline state differs from its integrity report")
            write_json(path, report)
        if errors:
            raise RuntimeError(
                f"Pipeline state integrity failed with {len(errors)} error(s); see "
                f"{relative_posix(path, self.config.repo_root)}"
            )
        return path

    def finalize_release(self) -> list[Path]:
        unusable = []
        for item in self.config.items:
            state = StageState(
                self.config,
                "freeze",
                item,
                STAGE_VERSIONS["freeze"],
            )
            try:
                state.require_success()
            except StageStateError as exc:
                unusable.append(str(exc))
        if unusable:
            raise RuntimeError(
                "Cannot finalize before every freeze shard succeeds: "
                + "; ".join(unusable[:20])
            )
        validation_json, validation_markdown = self.aggregate_validation()
        validation = read_json(validation_json)
        if validation.get("status") != "ready":
            raise RuntimeError("Cannot finalize a release with non-ready items")
        state_report = self.reconcile_state()
        release_outputs = aggregate_release(self.config)
        return [
            validation_json,
            validation_markdown,
            state_report,
            *release_outputs,
            *seal_completion_release(self.config),
        ]

    def plan(self) -> Path:
        seal = (
            self.config.output_root
            / "governance"
            / "v2"
            / "completion_manifest.json"
        )
        if self.config.is_completion_profile and seal.is_file():
            raise RuntimeError(
                "dataset release is sealed; planning requires a new dataset version"
            )
        if self.config.is_shard:
            raise ValueError("Cannot create a shard plan from a shard configuration")
        lock_path = self.config.output_root / "run" / "locked_config.json"
        lock_guard = lock_path.with_suffix(".lock")
        lock_guard.parent.mkdir(parents=True, exist_ok=True)
        lock = {
            "schema_version": "cadengbench.pipeline-config-lock.v1",
            "run_id": self.config.run_id,
            "config_sha256": self.config.config_sha256,
            "source_config_path": relative_posix(self.config.path, self.config.repo_root),
            "locked_at": utc_now(),
            "config": self.config.raw,
        }
        import fcntl

        with lock_guard.open("a", encoding="utf-8") as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
            if lock_path.is_file():
                existing = read_json(lock_path)
                if existing.get("config_sha256") != self.config.config_sha256:
                    raise RuntimeError(
                        "Output root is already locked to a different configuration"
                    )
            else:
                write_json(lock_path, lock)
            shards = []
            shard_root = self.config.output_root / "run" / "shards"
            for index, item in enumerate(self.config.items):
                shard_raw = {
                    **self.config.raw,
                    "profile_kind": "shard",
                    "parent_config_sha256": self.config.config_sha256,
                    "shard_index": index,
                    "items": [item.as_dict()],
                }
                shard_path = shard_root / f"shard-{index:06d}.json"
                write_json(shard_path, shard_raw)
                shards.append(
                    {
                        "array_index": index,
                        "shard_id": f"shard-{index:06d}",
                        "item_ids": [item.item_id],
                        "source_counts": {item.source_key: 1},
                        "resource_class": item.extra.get("resource_class", "standard"),
                        "config_path": relative_posix(shard_path, self.config.repo_root),
                        "config_sha256": sha256_json(shard_raw),
                    }
                )
            plan = {
                "schema_version": "cadengbench-p.shard-plan.v1",
                "run_id": self.config.run_id,
                "config_sha256": self.config.config_sha256,
                "created_at": utc_now(),
                "item_count": len(self.config.items),
                "stage_order": list(self.config.stages),
                "shards": shards,
            }
            path = self.config.output_root / "run" / "shard_plan.json"
            write_json(path, plan)
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
        return path

    def status(self) -> dict[str, Any]:
        matrix = []
        counts: Counter[str] = Counter()
        for item in self.config.items:
            stages = {}
            for stage in self.config.stages:
                state = StageState(
                    self.config,
                    stage,
                    item,
                    STAGE_VERSIONS[stage],
                )
                status = state.terminal_status()
                stages[stage] = status
                counts[f"{stage}:{status}"] += 1
            matrix.append({"item_id": item.item_id, "source_key": item.source_key, "stages": stages})
        return {
            "run_id": self.config.run_id,
            "dataset_version": self.config.dataset_version,
            "item_count": len(self.config.items),
            "counts": dict(sorted(counts.items())),
            "items": matrix,
        }

    def aggregate_validation(self) -> tuple[Path, Path]:
        records = []
        for item in self.config.items:
            path = self.config.output_root / "items" / item.item_id / "quality" / "quality_report.json"
            if not path.exists():
                records.append({"item_id": item.item_id, "status": "missing", "error_count": 1, "warning_count": 0})
            else:
                report = read_json(path)
                records.append(
                    {
                        "item_id": item.item_id,
                        "source_key": item.source_key,
                        "status": report["status"],
                        "error_count": report["error_count"],
                        "warning_count": report["warning_count"],
                    }
                )
        body = {
            "schema_version": "cadengbench-p.pilot-validation.v1",
            "dataset_version": self.config.dataset_version,
            "status": "ready" if all(record["status"] == "ready" for record in records) else "not_ready",
            "item_count": len(records),
            "ready_count": sum(record["status"] == "ready" for record in records),
            "error_count": sum(record["error_count"] for record in records),
            "warning_count": sum(record["warning_count"] for record in records),
            "items": records,
        }
        json_path = self.config.output_root / "reports" / "validation_summary.json"
        markdown_path = self.config.output_root / "reports" / "pilot_summary.md"
        sealed = (
            self.config.is_completion_profile
            and (
                self.config.output_root
                / "governance"
                / "v2"
                / "completion_manifest.json"
            ).is_file()
        )
        existing = read_json(json_path) if json_path.is_file() else None
        existing_body = (
            {key: value for key, value in existing.items() if key != "generated_at"}
            if existing is not None
            else None
        )
        summary = existing if existing_body == body else {**body, "generated_at": utc_now()}
        if existing != summary:
            if sealed:
                raise RuntimeError("sealed validation summary differs from item quality reports")
            write_json(json_path, summary)
        lines = [
            "# CADEngBench-P "
            + ("V2 Completion Pilot Summary" if self.config.is_completion_profile else "V1 Pilot Summary"),
            "",
            f"Status: **{summary['status']}**",
            "",
            "| Item | Source | Status | Errors | Warnings |",
            "|---|---|---:|---:|---:|",
        ]
        for record in records:
            lines.append(
                f"| `{record['item_id']}` | `{record.get('source_key', 'unknown')}` | "
                f"{record['status']} | {record['error_count']} | {record['warning_count']} |"
            )
        lines.extend(
            [
                "",
                "This report covers dataset construction only. It contains no benchmark-model evaluation results.",
                "",
            ]
        )
        markdown = "\n".join(lines)
        existing_markdown = markdown_path.read_text(encoding="utf-8") if markdown_path.is_file() else None
        if existing_markdown != markdown:
            if sealed:
                raise RuntimeError("sealed validation markdown differs from quality summary")
            write_text(markdown_path, markdown)
        return json_path, markdown_path

    def _write_run_log(self, stage: str, results: list[StageResult]) -> None:
        payload = {
            "run_id": self.config.run_id,
            "stage": stage,
            "completed_at": utc_now(),
            "results": [],
        }
        payload["results"] = [
            {
                "item_id": result.item_id,
                "status": result.status,
                "marker": relative_posix(result.marker, self.config.repo_root),
                "outputs": list(result.outputs),
            }
            for result in results
        ]
        for result in results:
            write_json(
                self.config.output_root
                / "run"
                / "stages"
                / stage
                / f"{result.item_id}.json",
                {
                    **payload,
                    "results": [
                        record
                        for record in payload["results"]
                        if record["item_id"] == result.item_id
                    ],
                },
            )
        if len(results) > 1:
            write_json(self.config.output_root / "run" / "last_stage.json", payload)
