"""Small, deterministic filesystem helpers used by every pipeline stage."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode(
        "ascii"
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    atomic_write(path, canonical_json_bytes(value))


def write_text(path: Path, value: str) -> None:
    atomic_write(path, value.encode("utf-8"))


def atomic_write(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary_path = Path(temporary)
        if temporary_path.exists():
            temporary_path.unlink()


def relative_posix(path: Path, root: Path) -> str:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path escapes repository root: {path}") from exc


def resolve_repo_path(root: Path, value: str) -> Path:
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"Configured path escapes repository root: {value}") from exc
    return candidate


def artifact_record(path: Path, root: Path, *, role: str, authority: str) -> dict[str, Any]:
    return {
        "artifact_id": f"sha256:{sha256_file(path)}",
        "path": relative_posix(path, root),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "role": role,
        "authority": authority,
    }


def hash_records(paths: Iterable[Path], root: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(paths, key=lambda item: item.as_posix()):
        if path.is_file():
            records.append(
                {
                    "path": relative_posix(path, root),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
    return records


def iter_files(path: Path) -> Iterable[Path]:
    if not path.exists():
        return []
    return (candidate for candidate in path.rglob("*") if candidate.is_file())


def executable_versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version
    import platform

    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    distributions = {
        "cadquery": "cadquery",
        "numpy": "numpy",
        "PIL": "Pillow",
        "jsonschema": "jsonschema",
    }
    for module_name, distribution_name in distributions.items():
        try:
            versions[module_name] = version(distribution_name)
        except PackageNotFoundError:
            versions[module_name] = None
    return versions
