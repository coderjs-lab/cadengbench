"""Fail-closed provenance for the paired pipeline and vLLM environments."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping

from cadengbench.headless_render import (
    HeadlessRenderRuntimeError,
    verify_runtime as verify_headless_render_runtime,
)


BUNDLE_SCHEMA_VERSION = "cadengbench-p.environment-bundle.v2"
MARKER_SCHEMA_VERSION = "cadengbench-p.environment-marker.v1"
SOURCE_INPUT_FILES = (
    "pyproject.toml",
    "uv.lock",
    "configs/production/cadengbench_p_vllm_linux_py312.lock",
    "configs/production/cadengbench_p_headless_render_runtime_v1.json",
    "hpc/patches/vllm-0.19.1-cpu-offload-block-size.patch",
)
METADATA_FILES = (
    "headless_render_environment.lock.json",
    "pipeline_environment.requirements.txt",
    "pipeline_environment.lock.txt",
    "vllm_requirements_source.lock.txt",
    "vllm_backport.lock.txt",
    "vllm_environment.requirements.txt",
    "vllm_environment.lock.txt",
)
ROLE_PACKAGES = {
    "pipeline": ("cadengbench", "cadquery", "cadquery-ocp"),
    "vllm": ("cadengbench", "torch", "transformers", "vllm"),
}


class EnvironmentBundleError(RuntimeError):
    """Raised when an environment pair lacks exact setup provenance."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    payload = (
        json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EnvironmentBundleError(f"environment JSON is unreadable: {path}") from exc
    if not isinstance(value, dict):
        raise EnvironmentBundleError(f"environment JSON is not an object: {path}")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(dict(value), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _installed_versions(python: Path, packages: tuple[str, ...]) -> dict[str, str]:
    program = (
        "import json,platform,sys;"
        "from importlib.metadata import version;"
        f"names={packages!r};"
        "print(json.dumps({'python':platform.python_version(),"
        "'packages':{name:version(name) for name in names}},sort_keys=True))"
    )
    try:
        result = subprocess.run(
            [str(python), "-c", program],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        value = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise EnvironmentBundleError(
            f"cannot inspect installed packages with {python}"
        ) from exc
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("python"), str)
        or not isinstance(value.get("packages"), dict)
        or set(value["packages"]) != set(packages)
        or any(not isinstance(version, str) for version in value["packages"].values())
    ):
        raise EnvironmentBundleError(f"invalid package inventory from {python}")
    return value


def _artifact(path: Path, *, root: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise EnvironmentBundleError(f"environment metadata is missing: {resolved}")
    try:
        relative = resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise EnvironmentBundleError(
            f"environment metadata escapes the build root: {resolved}"
        ) from exc
    return {
        "path": relative,
        "bytes": resolved.stat().st_size,
        "sha256": _sha256_file(resolved),
    }


def _environment_record(
    *,
    role: str,
    configured_path: Path,
    bundle_id: str,
) -> dict[str, Any]:
    try:
        resolved = configured_path.resolve(strict=True)
    except OSError as exc:
        raise EnvironmentBundleError(
            f"{role} environment cannot be resolved: {configured_path}"
        ) from exc
    python = resolved / "bin/python"
    if not python.is_file() or not os.access(python, os.X_OK):
        raise EnvironmentBundleError(f"{role} Python is unavailable: {python}")
    versions = _installed_versions(python, ROLE_PACKAGES[role])
    marker_body = {
        "schema_version": MARKER_SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "role": role,
        "resolved_path": resolved.as_posix(),
        "versions": versions,
    }
    marker = resolved / ".cadengbench_environment_bundle.json"
    _write_json(marker, {**marker_body, "marker_sha256": _sha256_json(marker_body)})
    return {
        "configured_path": configured_path.absolute().as_posix(),
        "resolved_path": resolved.as_posix(),
        "python_path": python.as_posix(),
        "versions": versions,
        "marker_path": marker.as_posix(),
        "marker_sha256": _sha256_file(marker),
    }


def _verify_headless_render_lock(*, repository: Path, root: Path) -> None:
    lock_path = root / "headless_render_environment.lock.json"
    lock = _read_object(lock_path)
    expected_config = (
        repository / "configs/production/cadengbench_p_headless_render_runtime_v1.json"
    ).resolve()
    if lock.get("config_path") != expected_config.as_posix():
        raise EnvironmentBundleError("headless-render lock binds a different config")
    runtime_root_value = lock.get("runtime_root")
    if not isinstance(runtime_root_value, str):
        raise EnvironmentBundleError("headless-render lock lacks a runtime root")
    try:
        verify_headless_render_runtime(
            runtime_root=Path(runtime_root_value),
            config_path=expected_config,
            lock_path=lock_path,
        )
    except HeadlessRenderRuntimeError as exc:
        raise EnvironmentBundleError(
            "headless-render runtime verification failed"
        ) from exc


def record_environment_bundle(
    *,
    output_path: Path,
    repo_root: Path,
    build_root: Path,
    pipeline_venv: Path,
    vllm_venv: Path,
    bundle_id: str,
) -> dict[str, Any]:
    """Record one validated environment pair, publishing its manifest last."""

    if not bundle_id or any(character.isspace() for character in bundle_id):
        raise EnvironmentBundleError(
            "environment bundle ID must be nonempty and space-free"
        )
    repository = repo_root.resolve()
    root = build_root.resolve()
    _verify_headless_render_lock(repository=repository, root=root)
    metadata = {name: _artifact(root / name, root=root) for name in METADATA_FILES}
    environments = {
        role: _environment_record(
            role=role,
            configured_path=path,
            bundle_id=bundle_id,
        )
        for role, path in (
            ("pipeline", pipeline_venv),
            ("vllm", vllm_venv),
        )
    }
    body = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "repo_root": repository.as_posix(),
        "build_root": root.as_posix(),
        "source_inputs": {
            name: _artifact(repository / name, root=repository)
            for name in SOURCE_INPUT_FILES
        },
        "metadata_files": metadata,
        "environments": environments,
    }
    manifest = {**body, "manifest_sha256": _sha256_json(body)}
    _write_json(output_path.resolve(), manifest)
    return manifest


def verify_environment_bundle(
    *,
    manifest_path: Path,
    repo_root: Path,
    build_root: Path,
    pipeline_venv: Path,
    vllm_venv: Path,
    verify_versions: bool = True,
) -> str:
    """Verify that both active environments belong to the recorded pair."""

    manifest = _read_object(manifest_path.resolve())
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise EnvironmentBundleError("invalid environment bundle schema")
    if manifest.get("manifest_sha256") != _sha256_json(body):
        raise EnvironmentBundleError("environment bundle digest mismatch")
    repository = repo_root.resolve()
    root = build_root.resolve()
    _verify_headless_render_lock(repository=repository, root=root)
    if manifest.get("repo_root") != repository.as_posix():
        raise EnvironmentBundleError("environment bundle binds a different repository")
    if manifest.get("build_root") != root.as_posix():
        raise EnvironmentBundleError("environment bundle binds a different build root")
    expected_source_inputs = {
        name: _artifact(repository / name, root=repository)
        for name in SOURCE_INPUT_FILES
    }
    if manifest.get("source_inputs") != expected_source_inputs:
        raise EnvironmentBundleError("environment bundle dependency inputs changed")
    expected_metadata = {
        name: _artifact(root / name, root=root) for name in METADATA_FILES
    }
    if manifest.get("metadata_files") != expected_metadata:
        raise EnvironmentBundleError("environment bundle metadata changed")

    environments = manifest.get("environments")
    if not isinstance(environments, dict) or set(environments) != set(ROLE_PACKAGES):
        raise EnvironmentBundleError("environment bundle roles are incomplete")
    for role, configured in (
        ("pipeline", pipeline_venv),
        ("vllm", vllm_venv),
    ):
        record = environments[role]
        if not isinstance(record, dict):
            raise EnvironmentBundleError(f"{role} environment record is invalid")
        try:
            resolved = configured.resolve(strict=True)
        except OSError as exc:
            raise EnvironmentBundleError(
                f"{role} environment cannot be resolved: {configured}"
            ) from exc
        if (
            record.get("configured_path") != configured.absolute().as_posix()
            or record.get("resolved_path") != resolved.as_posix()
            or record.get("python_path") != (resolved / "bin/python").as_posix()
        ):
            raise EnvironmentBundleError(f"{role} environment target changed")
        marker = Path(str(record.get("marker_path")))
        if (
            marker != resolved / ".cadengbench_environment_bundle.json"
            or not marker.is_file()
            or record.get("marker_sha256") != _sha256_file(marker)
        ):
            raise EnvironmentBundleError(f"{role} environment marker changed")
        marker_value = _read_object(marker)
        marker_body = {
            key: value for key, value in marker_value.items() if key != "marker_sha256"
        }
        if (
            marker_value.get("marker_sha256") != _sha256_json(marker_body)
            or marker_value.get("bundle_id") != manifest.get("bundle_id")
            or marker_value.get("role") != role
            or marker_value.get("resolved_path") != resolved.as_posix()
            or marker_value.get("versions") != record.get("versions")
        ):
            raise EnvironmentBundleError(f"{role} environment marker is invalid")
        if verify_versions and _installed_versions(
            resolved / "bin/python", ROLE_PACKAGES[role]
        ) != record.get("versions"):
            raise EnvironmentBundleError(f"{role} installed package versions changed")
    return str(manifest["manifest_sha256"])


def verify_recorded_environment_bundle(
    *,
    manifest_path: Path,
    repo_root: Path,
    build_root: Path,
    verify_versions: bool = True,
) -> str:
    """Verify a bundle using the configured paths sealed inside its manifest."""

    manifest = _read_object(manifest_path.resolve())
    environments = manifest.get("environments")
    if not isinstance(environments, dict):
        raise EnvironmentBundleError("environment bundle roles are missing")
    try:
        pipeline_venv = Path(str(environments["pipeline"]["configured_path"]))
        vllm_venv = Path(str(environments["vllm"]["configured_path"]))
    except (KeyError, TypeError) as exc:
        raise EnvironmentBundleError(
            "environment bundle configured paths are missing"
        ) from exc
    return verify_environment_bundle(
        manifest_path=manifest_path,
        repo_root=repo_root,
        build_root=build_root,
        pipeline_venv=pipeline_venv,
        vllm_venv=vllm_venv,
        verify_versions=verify_versions,
    )
