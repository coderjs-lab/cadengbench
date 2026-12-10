"""Deterministic, complete source-directory snapshot manifests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .canonical import GovernanceError, sha256_bytes, sha256_json


SCHEMA_VERSION = "cadengbench.source-snapshot.v1"
CHUNK_SIZE = 1024 * 1024


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _hash_file(path: Path) -> tuple[str, int]:
    before = path.stat(follow_symlinks=False)
    digest = __import__("hashlib").sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    after = path.stat(follow_symlinks=False)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise GovernanceError(f"source file changed while snapshotting: {path}")
    return digest.hexdigest(), after.st_size


def _walk(root: Path) -> tuple[list[str], list[Path]]:
    directories: list[str] = []
    files: list[Path] = []
    for current, directory_names, file_names in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        for name in sorted(directory_names):
            candidate = current_path / name
            if candidate.is_symlink():
                raise GovernanceError(f"source snapshot rejects symlink: {candidate}")
            directories.append(_relative(candidate, root))
        for name in sorted(file_names):
            candidate = current_path / name
            if candidate.is_symlink():
                raise GovernanceError(f"source snapshot rejects symlink: {candidate}")
            if not candidate.is_file():
                raise GovernanceError(f"source snapshot rejects non-regular entry: {candidate}")
            files.append(candidate)
    return sorted(directories), sorted(files, key=lambda path: path.as_posix())


def build_source_snapshot(root: Path) -> dict[str, Any]:
    """Capture all regular files and directories below ``root``.

    The source manifest identity includes paths and therefore detects layout changes. Its
    ``content_identity_sha256`` intentionally excludes paths, timestamps, ownership, and
    permissions so the same content multiset retains its content-only identity.
    """
    root = root.resolve()
    if not root.is_dir() or root.is_symlink():
        raise GovernanceError(f"source root must be a real directory: {root}")
    directories, paths = _walk(root)
    files = []
    for path in paths:
        digest, size = _hash_file(path)
        files.append({"path": _relative(path, root), "sha256": digest, "bytes": size})
    current_directories, current_paths = _walk(root)
    if directories != current_directories or paths != current_paths:
        raise GovernanceError(f"source directory changed while snapshotting: {root}")
    content_digests = sorted(entry["sha256"] for entry in files)
    body = {
        "schema_version": SCHEMA_VERSION,
        "file_count": len(files),
        "total_bytes": sum(entry["bytes"] for entry in files),
        "directories": directories,
        "files": files,
        "content_identity_sha256": sha256_json(content_digests),
    }
    return {**body, "manifest_sha256": sha256_json(body)}


def verify_source_snapshot(root: Path, snapshot: dict[str, Any]) -> None:
    """Fail unless a fresh snapshot exactly matches the supplied immutable record."""
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise GovernanceError("unsupported source snapshot schema")
    expected = dict(snapshot)
    manifest_digest = expected.pop("manifest_sha256", None)
    if manifest_digest != sha256_json(expected):
        raise GovernanceError("source snapshot manifest hash is invalid")
    current = build_source_snapshot(root)
    if current != snapshot:
        raise GovernanceError("source directory does not match its snapshot manifest")
