"""Content-addressed input snapshots for immutable annotation requests."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterator, Mapping

from .io import (
    atomic_write,
    canonical_json_bytes,
    read_json,
    relative_posix,
    sha256_bytes,
    sha256_file,
    write_json,
)


def snapshot_path_for_bundle(bundle_path: Path) -> Path:
    role = bundle_path.name.removesuffix(".bundle.json")
    return bundle_path.parent.parent / "bundle_snapshots" / f"{role}.snapshot.json"


def archive_bundle_inputs(
    repo_root: Path,
    bundle_path: Path,
    *,
    allow_solver_status_compat: bool = False,
) -> Path:
    bundle = read_json(bundle_path)
    object_root = bundle_path.parent.parent / "input_objects"
    records = []
    seen: set[tuple[str, str]] = set()
    for pointer_path, pointer in _artifact_pointers(bundle):
        key = (pointer["path"], pointer["sha256"])
        if key in seen:
            continue
        seen.add(key)
        source = (repo_root / pointer["path"]).resolve()
        try:
            source.relative_to(repo_root.resolve())
        except ValueError as exc:
            raise ValueError(
                f"annotation input path escapes repository: {pointer['path']}"
            ) from exc
        method = "live_file"
        if source.is_file() and sha256_file(source) == pointer["sha256"]:
            payload = source.read_bytes()
        else:
            payload = _embedded_payload(bundle, pointer)
            method = "embedded_canonical_json"
            if payload is None and allow_solver_status_compat:
                payload = _solver_status_compat_payload(source, pointer["sha256"])
                method = "compat_remove_later_solver_status"
            if payload is None:
                raise RuntimeError(
                    f"cannot archive historical annotation input {pointer['path']} "
                    f"with digest {pointer['sha256']}"
                )
        if sha256_bytes(payload) != pointer["sha256"]:
            raise RuntimeError(f"snapshot reconstruction hash mismatch: {pointer['path']}")
        suffix = source.suffix if source.suffix else ".bin"
        object_path = object_root / f"{pointer['sha256']}{suffix}"
        if object_path.is_file():
            if sha256_file(object_path) != pointer["sha256"]:
                raise RuntimeError(f"content-addressed object is corrupt: {object_path}")
        else:
            atomic_write(object_path, payload)
        records.append(
            {
                "json_path": pointer_path,
                "original_path": pointer["path"],
                "sha256": pointer["sha256"],
                "bytes": len(payload),
                "object_path": relative_posix(object_path, repo_root),
                "capture_method": method,
            }
        )
    snapshot = {
        "schema_version": "cadengbench-p.annotation-input-snapshot.v2",
        "bundle_id": bundle["bundle_id"],
        "bundle_path": relative_posix(bundle_path, repo_root),
        "bundle_sha256": sha256_file(bundle_path),
        "artifact_count": len(records),
        "artifacts": sorted(records, key=lambda record: (record["original_path"], record["sha256"])),
        "complete": True,
    }
    path = snapshot_path_for_bundle(bundle_path)
    write_json(path, snapshot)
    return path


def verified_snapshot_lookup(
    repo_root: Path, bundle_path: Path
) -> tuple[dict[tuple[str, str], Path], list[str]]:
    path = snapshot_path_for_bundle(bundle_path)
    if not path.is_file():
        return {}, [f"annotation input snapshot is missing: {relative_posix(path, repo_root)}"]
    snapshot = read_json(path)
    errors = []
    if snapshot.get("bundle_sha256") != sha256_file(bundle_path):
        errors.append("annotation input snapshot references a different bundle digest")
    lookup = {}
    for record in snapshot.get("artifacts") or []:
        object_path = (repo_root / str(record.get("object_path", ""))).resolve()
        expected = record.get("sha256")
        original = record.get("original_path")
        if not isinstance(expected, str) or not isinstance(original, str):
            errors.append("annotation input snapshot contains an invalid artifact record")
            continue
        try:
            object_path.relative_to(repo_root.resolve())
        except ValueError:
            errors.append(f"annotation input snapshot object escapes repository: {original}")
            continue
        if not object_path.is_file() or sha256_file(object_path) != expected:
            errors.append(f"annotation input snapshot object is missing or corrupt: {original}")
            continue
        lookup[(original, expected)] = object_path
    if snapshot.get("artifact_count") != len(snapshot.get("artifacts") or []):
        errors.append("annotation input snapshot artifact count mismatch")
    return lookup, errors


def _artifact_pointers(value: Any, path: str = "") -> Iterator[tuple[str, dict[str, str]]]:
    if isinstance(value, dict):
        artifact_path = value.get("path")
        digest = value.get("sha256")
        if isinstance(artifact_path, str) and isinstance(digest, str):
            yield path or "/", {"path": artifact_path, "sha256": digest}
        for key, child in value.items():
            yield from _artifact_pointers(child, f"{path}/{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _artifact_pointers(child, f"{path}/{index}")


def _embedded_payload(value: Any, target: Mapping[str, str]) -> bytes | None:
    if isinstance(value, dict):
        artifact = value.get("artifact")
        if (
            isinstance(artifact, dict)
            and artifact.get("path") == target["path"]
            and artifact.get("sha256") == target["sha256"]
            and "value" in value
        ):
            payload = canonical_json_bytes(value["value"])
            if sha256_bytes(payload) == target["sha256"]:
                return payload
        for child in value.values():
            payload = _embedded_payload(child, target)
            if payload is not None:
                return payload
    elif isinstance(value, list):
        for child in value:
            payload = _embedded_payload(child, target)
            if payload is not None:
                return payload
    return None


def _solver_status_compat_payload(source: Path, expected_hash: str) -> bytes | None:
    if "/parametric/relations/" not in source.as_posix() or not source.is_file():
        return None
    value = copy.deepcopy(read_json(source))
    validation = (value.get("promotion") or {}).get("validation")
    if not isinstance(validation, dict) or "solver_status" not in validation:
        return None
    validation.pop("solver_status")
    payload = canonical_json_bytes(value)
    return payload if sha256_bytes(payload) == expected_hash else None
