"""Content identities and atomic publication helpers for durable evidence."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any, Iterator, Mapping, Sequence
from uuid import uuid4

from .io import sha256_bytes, sha256_file, sha256_json


CODE_SNAPSHOT_VERSION = "cadengbench.code-snapshot.v1"
RUNTIME_IDENTITY_VERSION = "cadengbench.runtime-identity.v1"


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fsync_directory(path: Path) -> None:
    """Durably commit a publish-last record in its containing directory."""

    _fsync_directory(path)


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    try:
        relative = resolved.relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"integrity artifact escapes its root: {path}") from exc
    if path.is_symlink() or not resolved.is_file():
        raise ValueError(f"integrity artifact is not a regular file: {path}")
    before = resolved.stat()
    digest = sha256_file(resolved)
    after = resolved.stat()
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if before_identity != after_identity:
        raise RuntimeError(f"integrity artifact changed while hashing: {resolved}")
    return {"path": relative, "sha256": digest, "bytes": after.st_size}


def code_snapshot_manifest(project_root: Path) -> dict[str, Any]:
    """Hash the complete benchmark Python/schema implementation snapshot."""

    root = project_root.resolve()
    candidates = [
        *sorted((root / "src" / "cadengbench").rglob("*.py")),
        *sorted((root / "schemas").rglob("*.json")),
    ]
    candidates.extend(
        path for path in (root / "pyproject.toml", root / "uv.lock") if path.is_file()
    )
    unique = sorted(set(candidates), key=lambda path: path.as_posix())
    if not unique:
        raise FileNotFoundError(f"no benchmark implementation files found under {root}")
    files = [_file_record(path, root) for path in unique]
    body = {
        "schema_version": CODE_SNAPSHOT_VERSION,
        "project_root": root.as_posix(),
        "files": files,
        "file_count": len(files),
        "files_sha256": sha256_json(files),
    }
    return {**body, "snapshot_sha256": sha256_json(body)}


def _distribution_manifest() -> list[dict[str, Any]]:
    records = []
    for distribution in metadata.distributions():
        name = str(distribution.metadata.get("Name") or "").strip()
        if not name:
            continue
        direct_url = distribution.read_text("direct_url.json")
        records.append(
            {
                "name": name,
                "version": str(distribution.version),
                "direct_url_sha256": (
                    sha256_bytes(direct_url.encode("utf-8"))
                    if direct_url is not None
                    else None
                ),
            }
        )
    return sorted(
        records,
        key=lambda value: (value["name"].casefold(), value["version"]),
    )


def runtime_identity() -> dict[str, Any]:
    """Return a secret-free identity for the active Python/CAD environment."""

    executable = Path(sys.executable).resolve(strict=True)
    distributions = _distribution_manifest()
    marker = Path(sys.prefix).resolve() / ".cadengbench_environment_bundle.json"
    marker_record = None
    if marker.is_file():
        marker_record = {
            "path": marker.resolve().as_posix(),
            "sha256": sha256_file(marker),
            "bytes": marker.stat().st_size,
        }
    body = {
        "schema_version": RUNTIME_IDENTITY_VERSION,
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "version_detail": sys.version,
            "cache_tag": sys.implementation.cache_tag,
            "executable": {
                "path": executable.as_posix(),
                "sha256": sha256_file(executable),
                "bytes": executable.stat().st_size,
            },
            "prefix": Path(sys.prefix).resolve().as_posix(),
        },
        "platform": platform.platform(),
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
        "installed_distributions": distributions,
        "installed_distribution_count": len(distributions),
        "installed_distributions_sha256": sha256_json(distributions),
        "environment_bundle_marker": marker_record,
    }
    return {**body, "identity_sha256": sha256_json(body)}


@contextmanager
def advisory_lock(path: Path) -> Iterator[None]:
    """Hold one persistent process lock for a complete publication transaction."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)


def create_unpublished_generation(generations_root: Path) -> tuple[str, Path]:
    """Create a unique generation that is non-authoritative until its seal is published."""

    generations_root.mkdir(parents=True, exist_ok=True)
    generation_id = uuid4().hex
    generation = generations_root / generation_id
    generation.mkdir()
    _fsync_directory(generations_root)
    return generation_id, generation


def discard_unpublished_generation(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def seal_generation(generation: Path) -> None:
    """Flush a complete generation before an atomic authority record points to it."""

    for candidate in sorted(generation.rglob("*"), key=lambda path: path.as_posix()):
        if candidate.is_symlink():
            raise ValueError(f"certification generation contains a symlink: {candidate}")
        if candidate.is_file():
            with candidate.open("rb") as handle:
                os.fsync(handle.fileno())
        elif not candidate.is_dir():
            raise ValueError(
                f"certification generation contains an unsupported entry: {candidate}"
            )
    for directory in sorted(
        (path for path in generation.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        _fsync_directory(directory)
    _fsync_directory(generation)
    _fsync_directory(generation.parent)


def artifact_manifest(path: Path, *, root: Path) -> list[dict[str, Any]]:
    """Hash every regular file in a generation and reject untracked entry types."""

    generation = path.resolve(strict=True)
    candidates = sorted(generation.rglob("*"), key=lambda value: value.as_posix())
    for candidate in candidates:
        if candidate.is_symlink():
            raise ValueError(f"certification artifact is symlinked: {candidate}")
        if not candidate.is_file() and not candidate.is_dir():
            raise ValueError(f"unsupported certification artifact entry: {candidate}")
    return [_file_record(candidate, root) for candidate in candidates if candidate.is_file()]


def validate_closed_artifact_manifest(
    records: Sequence[Mapping[str, Any]],
    *,
    generation_root: Path,
    record_root: Path,
) -> None:
    """Verify both listed hashes and closure over the full generation tree."""

    expected = artifact_manifest(generation_root, root=record_root)
    observed = [dict(record) for record in records]
    if observed != expected:
        raise ValueError("certification generated-artifact manifest differs")
