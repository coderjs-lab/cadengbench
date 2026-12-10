"""Immutable completion manifests for fully materialized construction outputs."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

from .canonical import GovernanceError, canonical_json_bytes, require_mapping, require_nonempty_string, sha256_json
from .manifests import verify_selection_manifest


def _safe_relative(path: str) -> str:
    require_nonempty_string(path, "artifact path")
    candidate = Path(path)
    if candidate.is_absolute() or ".." in candidate.parts or path != candidate.as_posix():
        raise GovernanceError(f"artifact path is not a safe relative POSIX path: {path}")
    return path


def _hash_file(path: Path) -> tuple[str, int]:
    import hashlib

    before = path.stat(follow_symlinks=False)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat(follow_symlinks=False)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise GovernanceError(f"artifact changed while completing: {path}")
    return digest.hexdigest(), after.st_size


def _artifact_manifest(root: Path, expected_artifacts: Sequence[str]) -> list[dict[str, Any]]:
    expected = sorted({_safe_relative(path) for path in expected_artifacts})
    if not expected:
        raise GovernanceError("completion requires expected artifacts")
    actual = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise GovernanceError(f"completion rejects symlinked artifact: {path}")
        if path.is_file():
            actual.append(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise GovernanceError(f"completion rejects unsupported artifact entry: {path}")
    if sorted(actual) != expected:
        raise GovernanceError("completion artifacts differ from the declared expected set")
    records = []
    for relative in expected:
        digest, size = _hash_file(root / relative)
        records.append({"path": relative, "sha256": digest, "bytes": size})
    if sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()) != expected:
        raise GovernanceError("artifact tree changed while completing")
    return records


def build_completion_manifest(
    artifact_root: Path,
    selection_manifest: Mapping[str, Any],
    expected_artifacts: Sequence[str],
) -> dict[str, Any]:
    """Seal an exact output tree against a verified scale-selection manifest."""
    artifact_root = artifact_root.resolve()
    if not artifact_root.is_dir() or artifact_root.is_symlink():
        raise GovernanceError("artifact_root must be a real directory")
    selection = verify_selection_manifest(selection_manifest)
    artifacts = _artifact_manifest(artifact_root, expected_artifacts)
    body = {
        "schema_version": "cadengbench.completion-manifest.v1",
        "selection_manifest_sha256": selection["selection_manifest_sha256"],
        "dataset_version": selection["dataset_version"],
        "environment_digest": selection["environment_digest"],
        "artifact_count": len(artifacts),
        "artifact_bytes": sum(item["bytes"] for item in artifacts),
        "artifact_manifest": artifacts,
        "artifact_tree_sha256": sha256_json(artifacts),
    }
    return {**body, "completion_manifest_sha256": sha256_json(body)}


def verify_completion_manifest(artifact_root: Path, manifest: Mapping[str, Any]) -> None:
    value = dict(require_mapping(manifest, "completion manifest"))
    digest = value.pop("completion_manifest_sha256", None)
    if digest != sha256_json(value):
        raise GovernanceError("completion manifest hash is invalid")
    required = {"schema_version", "artifact_manifest", "artifact_count", "artifact_bytes", "artifact_tree_sha256"}
    if not required.issubset(value) or value["schema_version"] != "cadengbench.completion-manifest.v1":
        raise GovernanceError("completion manifest schema is invalid")
    expected_paths = [entry.get("path") for entry in value["artifact_manifest"]]
    current = _artifact_manifest(Path(artifact_root).resolve(), expected_paths)
    if current != value["artifact_manifest"]:
        raise GovernanceError("completion artifact manifest is stale")
    if value["artifact_count"] != len(current) or value["artifact_bytes"] != sum(item["bytes"] for item in current):
        raise GovernanceError("completion aggregate counts are invalid")
    if value["artifact_tree_sha256"] != sha256_json(current):
        raise GovernanceError("completion artifact tree hash is invalid")


def write_completion_manifest_immutable(path: Path, manifest: Mapping[str, Any]) -> None:
    """Write once. A pre-existing destination is never replaced or silently refreshed."""
    value = dict(require_mapping(manifest, "completion manifest"))
    if value.get("completion_manifest_sha256") != sha256_json(
        {key: item for key, item in value.items() if key != "completion_manifest_sha256"}
    ):
        raise GovernanceError("refusing to write an invalid completion manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = None
    temporary_path = None
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        temporary_path = Path(temporary)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(canonical_json_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
    except FileExistsError as exc:
        raise GovernanceError(f"completion manifest already exists: {path}") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
