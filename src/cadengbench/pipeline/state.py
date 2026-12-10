"""Item-level, content-hashed pipeline stage state."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import time
import traceback
from typing import Any, Callable
from uuid import uuid4

from .config import ItemConfig, PipelineConfig
from .io import (
    executable_versions,
    hash_records,
    read_json,
    resolve_repo_path,
    sha256_json,
    utc_now,
    write_json,
)


STATE_CONTRACT_VERSION = "cadengbench.pipeline-state.v4"


@dataclass(frozen=True)
class StageResult:
    stage: str
    item_id: str
    status: str
    marker: Path
    outputs: tuple[str, ...]


class StageStateError(RuntimeError):
    """A stage marker set cannot be used as durable pipeline state."""


class CorruptStageStateError(StageStateError):
    """A stage has mutually incompatible marker files."""


class StageState:
    def __init__(self, config: PipelineConfig, stage: str, item: ItemConfig, version: str):
        self.config = config
        self.stage = stage
        self.item = item
        self.version = version
        self.state_dir = config.output_root / "state" / stage / item.item_id
        self.success_path = self.state_dir / "_SUCCESS.json"
        self.failed_path = self.state_dir / "_FAILED.json"
        self.running_path = self.state_dir / "_RUNNING.json"
        self.lock_path = self.state_dir / "_LOCK"
        self.item_lock_path = (
            config.output_root / "state" / "_item_locks" / f"{item.item_id}.lock"
        )

    @staticmethod
    def _marker_status(state_dir: Path) -> str:
        success = (state_dir / "_SUCCESS.json").is_file()
        failed = (state_dir / "_FAILED.json").is_file()
        running = (state_dir / "_RUNNING.json").is_file()
        if success and failed:
            return "corrupt"
        if running and (success or failed):
            return "corrupt"
        if success:
            return "success"
        if failed:
            return "failed"
        if running:
            return "running"
        return "pending"

    def terminal_status(self) -> str:
        return self._marker_status(self.state_dir)

    @staticmethod
    def _add_exception_note(exc: BaseException, note: str) -> None:
        add_note = getattr(exc, "add_note", None)
        if add_note is not None:
            add_note(note)

    def require_success(self, *, verify_outputs: bool = True) -> dict[str, Any]:
        status = self.terminal_status()
        label = f"{self.stage}/{self.item.item_id}"
        if status == "corrupt":
            raise CorruptStageStateError(
                f"{label} has conflicting terminal or in-progress markers"
            )
        if status != "success":
            raise StageStateError(f"{label} marker state is {status}, not success")
        try:
            record = read_json(self.success_path)
        except (OSError, ValueError) as exc:
            raise StageStateError(f"{label} has an unreadable success marker") from exc
        if not isinstance(record, dict):
            raise StageStateError(f"{label} success marker is not an object")
        expected = {
            "state_contract_version": STATE_CONTRACT_VERSION,
            "status": "success",
            "run_id": self.config.run_id,
            "config_sha256": self.config.lock_sha256,
            "stage": self.stage,
            "stage_version": self.version,
            "item_id": self.item.item_id,
            "item_config_sha256": sha256_json(self.item.as_dict()),
        }
        mismatches = [
            key for key, value in expected.items() if record.get(key) != value
        ]
        if mismatches:
            raise StageStateError(
                f"{label} success marker has invalid fields: {', '.join(mismatches)}"
            )
        if verify_outputs:
            output_errors = self._output_manifest_errors(record)
            if output_errors:
                raise StageStateError(
                    f"{label} success marker has invalid outputs: "
                    + "; ".join(output_errors)
                )
        return record

    def _read_dependency_marker(self, marker: Path) -> dict[str, Any]:
        marker = marker.resolve()
        try:
            relative = marker.relative_to(self.config.output_root.resolve())
        except ValueError as exc:
            raise StageStateError(
                f"Dependency marker escapes the output root: {marker}"
            ) from exc
        if (
            len(relative.parts) != 4
            or relative.parts[0] != "state"
            or relative.parts[2] != self.item.item_id
            or relative.parts[3] != "_SUCCESS.json"
        ):
            raise StageStateError(f"Dependency marker path is invalid: {marker}")
        status = StageState._marker_status(marker.parent)
        label = marker.parent.as_posix()
        if status == "corrupt":
            raise CorruptStageStateError(
                f"Dependency {label} has conflicting terminal or in-progress markers"
            )
        if status != "success":
            raise StageStateError(f"Dependency {label} state is {status}, not success")
        try:
            record = read_json(marker)
        except (OSError, ValueError) as exc:
            raise StageStateError(f"Dependency marker is unreadable: {marker}") from exc
        if not isinstance(record, dict) or record.get("status") != "success":
            raise StageStateError(f"Dependency marker is not successful: {marker}")
        dependency_stage = relative.parts[1]
        dependency_version = record.get("stage_version")
        if not isinstance(dependency_version, str) or not dependency_version:
            raise StageStateError(f"Dependency stage version is missing: {marker}")
        dependency_state = StageState(
            self.config,
            dependency_stage,
            self.item,
            dependency_version,
        )
        if dependency_state.success_path.resolve() != marker:
            raise StageStateError(f"Dependency marker path is noncanonical: {marker}")
        return dependency_state.require_success()

    def input_hash(
        self,
        dependency_markers: list[Path],
        external_inputs: list[dict[str, Any]] | None = None,
    ) -> str:
        dependencies = []
        for marker in dependency_markers:
            record = self._read_dependency_marker(marker)
            dependencies.append(
                {
                    "path": marker.relative_to(self.config.output_root).as_posix(),
                    "run_id": record.get("run_id"),
                    "config_sha256": record.get("config_sha256"),
                    "generation_id": record.get("generation_id"),
                    "stage": record.get("stage"),
                    "stage_version": record.get("stage_version"),
                    "input_hash": record.get("input_hash"),
                    "output_hash": record.get("output_hash"),
                }
            )
        return sha256_json(
            {
                "config_sha256": self.config.lock_sha256,
                "run_id": self.config.run_id,
                "item": self.item.as_dict(),
                "stage": self.stage,
                "stage_version": self.version,
                "dependencies": dependencies,
                "external_inputs": external_inputs or [],
            }
        )

    def is_current(self, input_hash: str) -> bool:
        status = self.terminal_status()
        if status == "corrupt":
            raise CorruptStageStateError(
                f"{self.stage}/{self.item.item_id} has conflicting terminal or in-progress markers"
            )
        if status != "success":
            return False
        try:
            record = self.require_success()
        except StageStateError:
            return False
        return record.get("input_hash") == input_hash

    def reconcile_output_manifest(self) -> dict[str, Any]:
        """Drop legacy shared outputs while preserving every owned historical hash."""
        record = self.require_success(verify_outputs=False)
        recorded_outputs = record.get("outputs")
        if not isinstance(recorded_outputs, list):
            raise ValueError(f"Invalid output manifest: {self.success_path}")
        retained_outputs = []
        paths = []
        for output in recorded_outputs:
            if not isinstance(output, dict) or not isinstance(output.get("path"), str):
                raise ValueError(f"Invalid output record: {self.success_path}")
            path = resolve_repo_path(self.config.repo_root, output["path"])
            if self._is_stage_owned_output(path):
                paths.append(path)
                retained_outputs.append(output)
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Cannot reconcile missing stage outputs: "
                + ", ".join(path.as_posix() for path in missing)
            )
        retained_outputs = sorted(retained_outputs, key=lambda output: output["path"])
        current_outputs = hash_records(paths, self.config.repo_root)
        if current_outputs != retained_outputs:
            raise RuntimeError(
                f"Refusing to reconcile modified stage-owned outputs: {self.success_path}"
            )
        record["outputs"] = retained_outputs
        record["output_hash"] = sha256_json(retained_outputs)
        record["state_contract_version"] = STATE_CONTRACT_VERSION
        record["run_id"] = self.config.run_id
        record["config_sha256"] = self.config.lock_sha256
        record["item_config_sha256"] = sha256_json(self.item.as_dict())
        record["output_manifest_reconciled_at"] = utc_now()
        self._write_marker(self.success_path, record)
        return record

    def verify_recorded_outputs(self) -> tuple[bool, list[str]]:
        errors: list[str] = []
        status = self.terminal_status()
        if status != "success":
            return False, [f"stage marker state is {status}"]
        try:
            record = self.require_success(verify_outputs=False)
        except StageStateError as exc:
            return False, [str(exc)]
        errors.extend(self._output_manifest_errors(record))
        return not errors, errors

    def _output_manifest_errors(self, record: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        recorded_outputs = record.get("outputs")
        if not isinstance(recorded_outputs, list):
            return ["outputs is not a list"]
        paths: list[Path] = []
        observed_paths: set[str] = set()
        for output in recorded_outputs:
            if (
                not isinstance(output, dict)
                or not isinstance(output.get("path"), str)
                or not isinstance(output.get("sha256"), str)
                or not isinstance(output.get("bytes"), int)
            ):
                errors.append("malformed output record")
                continue
            raw_path = output["path"]
            if raw_path in observed_paths:
                errors.append(f"duplicate output: {raw_path}")
                continue
            observed_paths.add(raw_path)
            try:
                path = resolve_repo_path(self.config.repo_root, raw_path)
            except (TypeError, ValueError):
                errors.append(f"escaped output: {raw_path}")
                continue
            if not self._is_stage_owned_output(path):
                errors.append(f"non-owned output: {raw_path}")
            elif not path.is_file():
                errors.append(f"missing output: {raw_path}")
            else:
                paths.append(path)
        if errors:
            return errors
        try:
            current = hash_records(paths, self.config.repo_root)
        except (OSError, ValueError) as exc:
            return [f"cannot hash recorded outputs: {exc}"]
        if current != recorded_outputs:
            errors.append("recorded output hashes differ from the filesystem")
        if record.get("output_hash") != sha256_json(current):
            errors.append("aggregate output hash differs from the filesystem")
        return errors

    def _stage_owned_output_paths(self, paths: list[Path]) -> list[Path]:
        owned: dict[Path, Path] = {}
        for path in paths:
            candidate = Path(path)
            candidate = (
                candidate if candidate.is_absolute() else self.config.repo_root / candidate
            )
            candidate = candidate.resolve()
            if self._is_stage_owned_output(candidate):
                owned[candidate] = candidate
        return sorted(owned.values(), key=lambda path: path.as_posix())

    def _validation_owned_output_paths(self) -> list[Path]:
        if self.stage != "validate":
            return []
        quality_root = (
            self.config.output_root / "items" / self.item.item_id / "quality"
        )
        if not quality_root.exists():
            return []
        discovered = []
        for candidate in sorted(quality_root.rglob("*"), key=lambda path: path.as_posix()):
            if candidate.is_symlink():
                raise ValueError(
                    f"validation evidence contains a symlink: {candidate}"
                )
            if candidate.is_dir():
                continue
            if not candidate.is_file():
                raise ValueError(
                    f"validation evidence contains an unsupported entry: {candidate}"
                )
            if candidate.name.endswith(".lock"):
                continue
            discovered.append(candidate)
        return discovered

    def _is_stage_owned_output(self, path: Path) -> bool:
        candidate = path.resolve()
        item_root = (
            self.config.output_root / "items" / self.item.item_id
        ).resolve()
        release_record = (
            self.config.output_root / "release" / "items" / f"{self.item.item_id}.json"
        ).resolve()
        if self.stage == "freeze":
            return candidate == release_record
        try:
            relative = candidate.relative_to(item_root)
        except ValueError:
            return False
        if relative == Path("item.json"):
            return False
        parts = relative.parts
        if parts and parts[0] == "annotations" and any(
            part in {"candidates", "critics"} for part in parts[1:]
        ):
            return False
        if self.stage == "ingest":
            return bool(parts) and parts[0] == "source"
        if self.stage == "facts":
            return (
                bool(parts)
                and parts[0] == "facts"
                and path.name != "feature_grounding.json"
            )
        if self.stage == "render":
            return (bool(parts) and parts[0] == "visuals") or (
                bool(parts) and parts[0] == "facts" and path.name == "feature_grounding.json"
            )
        if self.stage == "edits":
            return parts[:2] == ("domain", "parametric_edits")
        if self.stage == "manufacturing":
            return parts[:2] == ("domain", "manufacturing")
        if self.stage == "bundle":
            return (
                relative == Path("annotations/bundle_index.json")
                or parts[:2] == ("annotations", "bundles")
                or parts[:2] == ("annotations", "prompts")
            )
        if self.stage == "promote":
            return (
                (bool(parts) and parts[0] == "claims")
                or relative == Path("annotations/run_records.json")
                or relative == Path("annotations/text_annotations.json")
                or parts[:3] == ("completion", "v2", "task_prompts")
            )
        if self.stage == "validate":
            return bool(parts) and parts[0] == "quality"
        return True

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _write_marker(self, path: Path, record: dict[str, Any]) -> None:
        write_json(path, record)
        self._fsync_directory(path.parent)

    def _remove_marker(self, path: Path) -> None:
        if path.exists():
            path.unlink()
            self._fsync_directory(path.parent)

    def _archive_marker(self, path: Path, generation_id: str, name: str) -> None:
        if not path.exists():
            return
        history_dir = self.state_dir / "history" / generation_id
        history_dir.mkdir(parents=True, exist_ok=True)
        target = history_dir / name
        os.replace(path, target)
        self._fsync_directory(history_dir)
        self._fsync_directory(self.state_dir)

    def _begin_generation(
        self,
        generation_id: str,
        input_hash: str,
        started_at: str,
    ) -> None:
        status = self.terminal_status()
        if status == "corrupt":
            raise CorruptStageStateError(
                f"{self.stage}/{self.item.item_id} has conflicting terminal or in-progress markers"
            )
        self._archive_marker(
            self.success_path, generation_id, "replaced_SUCCESS.json"
        )
        self._archive_marker(self.failed_path, generation_id, "replaced_FAILED.json")
        self._archive_marker(
            self.running_path, generation_id, "replaced_RUNNING.json"
        )
        self._write_marker(
            self.running_path,
            {
                "schema_version": "cadengbench.pipeline-running.v1",
                "state_contract_version": STATE_CONTRACT_VERSION,
                "status": "running",
                "run_id": self.config.run_id,
                "config_sha256": self.config.lock_sha256,
                "stage": self.stage,
                "stage_version": self.version,
                "item_id": self.item.item_id,
                "item_config_sha256": sha256_json(self.item.as_dict()),
                "generation_id": generation_id,
                "input_hash": input_hash,
                "started_at": started_at,
            },
        )

    @contextmanager
    def _locked(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.item_lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.item_lock_path.open("a+b") as item_guard, self.lock_path.open(
            "a+b"
        ) as stage_guard:
            fcntl.flock(item_guard.fileno(), fcntl.LOCK_EX)
            try:
                fcntl.flock(stage_guard.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(stage_guard.fileno(), fcntl.LOCK_UN)
            finally:
                fcntl.flock(item_guard.fileno(), fcntl.LOCK_UN)

    def _failure_record(
        self,
        *,
        exc: BaseException,
        generation_id: str,
        input_hash: str,
        started_at: str,
        start: float,
    ) -> dict[str, Any]:
        return {
            "schema_version": "cadengbench.pipeline-state.v1",
            "state_contract_version": STATE_CONTRACT_VERSION,
            "status": "failed",
            "outcome": "failed" if isinstance(exc, Exception) else "interrupted",
            "run_id": self.config.run_id,
            "config_sha256": self.config.lock_sha256,
            "stage": self.stage,
            "stage_version": self.version,
            "item_id": self.item.item_id,
            "item_config_sha256": sha256_json(self.item.as_dict()),
            "generation_id": generation_id,
            "input_hash": input_hash,
            "started_at": started_at,
            "completed_at": utc_now(),
            "duration_seconds": round(time.monotonic() - start, 6),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }

    def _record_failure(
        self,
        *,
        exc: BaseException,
        generation_id: str,
        input_hash: str,
        started_at: str,
        start: float,
    ) -> None:
        record = self._failure_record(
            exc=exc,
            generation_id=generation_id,
            input_hash=input_hash,
            started_at=started_at,
            start=start,
        )
        try:
            self._archive_marker(
                self.success_path, generation_id, "uncommitted_SUCCESS.json"
            )
            self._write_marker(self.failed_path, record)
        except BaseException as marker_exc:
            try:
                persisted = read_json(self.failed_path)
            except (OSError, ValueError):
                persisted = None
            if not (
                isinstance(persisted, dict)
                and persisted.get("status") == "failed"
                and persisted.get("generation_id") == generation_id
            ):
                self._add_exception_note(
                    exc, f"failed to persist failure marker: {marker_exc!r}"
                )
                return
        try:
            self._remove_marker(self.running_path)
        except OSError as marker_exc:
            self._add_exception_note(
                exc, f"failed to clear running marker: {marker_exc!r}"
            )

    def execute(
        self,
        function: Callable[[PipelineConfig, ItemConfig], list[Path]],
        dependency_markers: list[Path],
        *,
        force: bool = False,
        external_inputs: list[dict[str, Any]] | None = None,
    ) -> StageResult:
        with self._locked():
            if self.terminal_status() == "corrupt":
                raise CorruptStageStateError(
                    f"{self.stage}/{self.item.item_id} has conflicting terminal or in-progress markers"
                )
            input_hash = self.input_hash(dependency_markers, external_inputs)
            if not force and self.is_current(input_hash):
                record = read_json(self.success_path)
                return StageResult(
                    stage=self.stage,
                    item_id=self.item.item_id,
                    status="skipped_current",
                    marker=self.success_path,
                    outputs=tuple(item["path"] for item in record.get("outputs", [])),
                )
            generation_id = uuid4().hex
            started_at = utc_now()
            start = time.monotonic()
            try:
                self._begin_generation(generation_id, input_hash, started_at)
                output_paths = function(self.config, self.item)
                owned_output_paths = self._stage_owned_output_paths(
                    [*output_paths, *self._validation_owned_output_paths()]
                )
                missing_outputs = [
                    path for path in owned_output_paths if not path.is_file()
                ]
                if missing_outputs:
                    raise FileNotFoundError(
                        "Stage returned missing owned outputs: "
                        + ", ".join(path.as_posix() for path in missing_outputs)
                    )
                outputs = hash_records(owned_output_paths, self.config.repo_root)
                output_hash = sha256_json(outputs)
                record = {
                    "schema_version": "cadengbench.pipeline-state.v1",
                    "state_contract_version": STATE_CONTRACT_VERSION,
                    "status": "success",
                    "run_id": self.config.run_id,
                    "config_sha256": self.config.lock_sha256,
                    "stage": self.stage,
                    "stage_version": self.version,
                    "item_id": self.item.item_id,
                    "item_config_sha256": sha256_json(self.item.as_dict()),
                    "generation_id": generation_id,
                    "input_hash": input_hash,
                    "output_hash": output_hash,
                    "outputs": outputs,
                    "started_at": started_at,
                    "completed_at": utc_now(),
                    "duration_seconds": round(time.monotonic() - start, 6),
                    "environment": executable_versions(),
                }
                self._write_marker(self.success_path, record)
                self._remove_marker(self.running_path)
            except BaseException as exc:
                self._record_failure(
                    exc=exc,
                    generation_id=generation_id,
                    input_hash=input_hash,
                    started_at=started_at,
                    start=start,
                )
                raise
            return StageResult(
                stage=self.stage,
                item_id=self.item.item_id,
                status="success",
                marker=self.success_path,
                outputs=tuple(item["path"] for item in outputs),
            )
