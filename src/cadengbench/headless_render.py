"""Pinned, user-local Xvfb runtime for headless VTK rendering on HPC."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping
from urllib.request import Request, urlopen


CONFIG_SCHEMA = "cadengbench-p.headless-render-runtime-config.v1"
RUNTIME_SCHEMA = "cadengbench-p.headless-render-runtime.v1"
LOCK_SCHEMA = "cadengbench-p.headless-render-environment-lock.v1"
MANAGED_SCHEMA = "cadengbench-p.headless-render-managed-root.v1"


class HeadlessRenderRuntimeError(RuntimeError):
    """Raised when the pinned rendering runtime cannot be trusted."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = (
        json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HeadlessRenderRuntimeError(f"unreadable JSON artifact: {path}") from exc
    if not isinstance(value, dict):
        raise HeadlessRenderRuntimeError(f"JSON artifact is not an object: {path}")
    return value


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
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
    finally:
        temporary.unlink(missing_ok=True)


def load_runtime_config(path: Path) -> dict[str, Any]:
    config = _read_object(path.resolve())
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise HeadlessRenderRuntimeError("invalid headless-render config schema")
    runtime_id = config.get("runtime_id")
    packages = config.get("packages")
    patches = config.get("patches")
    display = config.get("display")
    host_gl_artifacts = config.get("host_gl_artifacts")
    vtk_wheel_library_globs = config.get("vtk_wheel_library_globs")
    if not isinstance(runtime_id, str) or not runtime_id:
        raise HeadlessRenderRuntimeError("headless-render runtime ID is missing")
    if not isinstance(packages, list) or not packages:
        raise HeadlessRenderRuntimeError("headless-render package list is empty")
    package_names: set[str] = set()
    package_files: set[str] = set()
    for package in packages:
        if not isinstance(package, dict):
            raise HeadlessRenderRuntimeError("invalid headless-render package record")
        name = package.get("name")
        filename = package.get("filename")
        url = package.get("url")
        digest = package.get("sha256")
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(filename, str)
            or not filename.endswith(".deb")
            or Path(filename).name != filename
            or not isinstance(url, str)
            or not url.startswith("https://")
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise HeadlessRenderRuntimeError("invalid headless-render package fields")
        if name in package_names or filename in package_files:
            raise HeadlessRenderRuntimeError("duplicate headless-render package")
        package_names.add(name)
        package_files.add(filename)
    if not isinstance(patches, list) or len(patches) != 2:
        raise HeadlessRenderRuntimeError("invalid Xvfb relocation patch list")
    for patch in patches:
        if not isinstance(patch, dict) or set(patch) != {"source", "replacement"}:
            raise HeadlessRenderRuntimeError("invalid Xvfb relocation patch")
        source = patch["source"]
        replacement = patch["replacement"]
        if (
            not isinstance(source, str)
            or not isinstance(replacement, str)
            or len(source.encode("ascii")) != len(replacement.encode("ascii"))
            or not source.startswith("/")
            or not replacement.startswith("/tmp/")
        ):
            raise HeadlessRenderRuntimeError("unsafe Xvfb relocation patch")
    if not isinstance(display, dict):
        raise HeadlessRenderRuntimeError("headless-render display profile is missing")
    for key in (
        "width",
        "height",
        "depth",
        "startup_timeout_seconds",
    ):
        if not isinstance(display.get(key), int) or display[key] < 1:
            raise HeadlessRenderRuntimeError(f"invalid display setting: {key}")
    if display.get("allocation") != "xvfb-displayfd":
        raise HeadlessRenderRuntimeError("invalid display-allocation policy")
    if (
        not isinstance(host_gl_artifacts, list)
        or not host_gl_artifacts
        or any(
            not isinstance(path, str) or not Path(path).is_absolute()
            for path in host_gl_artifacts
        )
        or len(set(host_gl_artifacts)) != len(host_gl_artifacts)
    ):
        raise HeadlessRenderRuntimeError("invalid host GL artifact list")
    if (
        not isinstance(vtk_wheel_library_globs, list)
        or not vtk_wheel_library_globs
        or any(
            not isinstance(pattern, str)
            or not pattern
            or "/" in pattern
            or ".." in pattern
            for pattern in vtk_wheel_library_globs
        )
        or len(set(vtk_wheel_library_globs)) != len(vtk_wheel_library_globs)
    ):
        raise HeadlessRenderRuntimeError("invalid VTK wheel library glob list")
    return config


def patch_xvfb_binary(payload: bytes, patches: list[dict[str, str]]) -> bytes:
    result = payload
    for patch in patches:
        source = patch["source"].encode("ascii") + b"\x00"
        replacement = patch["replacement"].encode("ascii") + b"\x00"
        count = result.count(source)
        if count != 1:
            raise HeadlessRenderRuntimeError(
                f"expected one Xvfb path {patch['source']!r}, found {count}"
            )
        result = result.replace(source, replacement, 1)
    return result


def _tree_summary(root: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    total_bytes = 0
    for path in sorted(
        candidate for candidate in root.rglob("*") if candidate.is_file()
    ):
        size = path.stat().st_size
        total_bytes += size
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "file_count": len(records),
        "total_bytes": total_bytes,
        "tree_sha256": sha256_json(records),
    }


def _download(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "CADEngBench-P/1"})
    temporary = destination.with_name(f".{destination.name}.download")
    temporary.unlink(missing_ok=True)
    try:
        with urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _package_records(
    packages_dir: Path, packages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for package in packages:
        path = packages_dir / package["filename"]
        if not path.is_file():
            raise HeadlessRenderRuntimeError(f"runtime package is missing: {path}")
        observed = sha256_file(path)
        if observed != package["sha256"]:
            raise HeadlessRenderRuntimeError(
                f"runtime package digest mismatch: {package['filename']}"
            )
        records.append(
            {
                **package,
                "bytes": path.stat().st_size,
            }
        )
    return records


def _runtime_body(
    *, runtime_root: Path, config_path: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    packages_dir = runtime_root / "packages"
    rootfs = runtime_root / "rootfs"
    xvfb = rootfs / "usr/bin/Xvfb.cadengbench"
    xkbcomp = rootfs / "usr/bin/xkbcomp"
    xkb_data = rootfs / "usr/share/X11/xkb"
    library_dir = rootfs / "usr/lib/x86_64-linux-gnu"
    managed_marker = runtime_root / "managed_runtime.json"
    required = (xvfb, xkbcomp, xkb_data, library_dir)
    if any(not path.exists() for path in required):
        raise HeadlessRenderRuntimeError("headless-render rootfs is incomplete")
    if not os.access(xvfb, os.X_OK) or not os.access(xkbcomp, os.X_OK):
        raise HeadlessRenderRuntimeError(
            "headless-render executables are not executable"
        )
    managed = _read_object(managed_marker)
    managed_body = {
        key: value for key, value in managed.items() if key != "marker_sha256"
    }
    if (
        managed.get("schema_version") != MANAGED_SCHEMA
        or managed.get("runtime_id") != config["runtime_id"]
        or managed.get("config_sha256") != sha256_file(config_path.resolve())
        or managed.get("marker_sha256") != sha256_json(managed_body)
    ):
        raise HeadlessRenderRuntimeError("invalid managed-runtime marker")
    package_records = _package_records(packages_dir, list(config["packages"]))
    return {
        "schema_version": RUNTIME_SCHEMA,
        "runtime_id": config["runtime_id"],
        "runtime_root": runtime_root.resolve().as_posix(),
        "config_path": config_path.resolve().as_posix(),
        "config_sha256": sha256_file(config_path.resolve()),
        "managed_marker_sha256": sha256_file(managed_marker),
        "packages": package_records,
        "rootfs": _tree_summary(rootfs),
        "executables": {
            "xvfb": {
                "path": xvfb.relative_to(runtime_root).as_posix(),
                "sha256": sha256_file(xvfb),
            },
            "xkbcomp": {
                "path": xkbcomp.relative_to(runtime_root).as_posix(),
                "sha256": sha256_file(xkbcomp),
            },
        },
        "xkb_data_path": xkb_data.relative_to(runtime_root).as_posix(),
        "library_path": library_dir.relative_to(runtime_root).as_posix(),
        "display": dict(config["display"]),
        "patches": list(config["patches"]),
    }


def _runtime_manifest(runtime_root: Path) -> dict[str, Any]:
    manifest_path = runtime_root / "runtime_manifest.json"
    manifest = _read_object(manifest_path)
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest.get("schema_version") != RUNTIME_SCHEMA:
        raise HeadlessRenderRuntimeError("invalid headless-render runtime schema")
    if manifest.get("manifest_sha256") != sha256_json(body):
        raise HeadlessRenderRuntimeError(
            "headless-render runtime manifest digest mismatch"
        )
    return manifest


def _linked_library_inventory(
    runtime_root: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    rootfs = runtime_root / "rootfs"
    library_dir = rootfs / "usr/lib/x86_64-linux-gnu"
    vtk_spec = importlib.util.find_spec("vtkmodules")
    if vtk_spec is None or vtk_spec.origin is None:
        raise HeadlessRenderRuntimeError(
            "cannot locate vtkmodules in the pipeline environment"
        )
    vtk_library_dir = Path(vtk_spec.origin).resolve().parent.parent / "vtk.libs"
    vtk_wheel_artifacts: set[Path] = set()
    for pattern in config["vtk_wheel_library_globs"]:
        matches = {
            candidate
            for candidate in vtk_library_dir.glob(pattern)
            if candidate.is_file()
        }
        if not matches:
            raise HeadlessRenderRuntimeError(
                f"VTK wheel library glob matched no files: {pattern}"
            )
        vtk_wheel_artifacts.update(matches)
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(
            None,
            (
                str(library_dir),
                str(vtk_library_dir),
                environment.get("LD_LIBRARY_PATH", ""),
            ),
        )
    )
    inputs = [
        rootfs / "usr/bin/Xvfb.cadengbench",
        rootfs / "usr/bin/xkbcomp",
        *(Path(value) for value in config["host_gl_artifacts"]),
        *sorted(vtk_wheel_artifacts, key=lambda value: value.as_posix()),
    ]
    input_records: list[dict[str, Any]] = []
    resolved_libraries: dict[str, dict[str, Any]] = {}
    for executable in inputs:
        if not executable.is_file():
            raise HeadlessRenderRuntimeError(
                f"linked-library input is missing: {executable}"
            )
        resolved_input = executable.resolve()
        input_records.append(
            {
                "path": executable.as_posix(),
                "resolved_path": resolved_input.as_posix(),
                "bytes": resolved_input.stat().st_size,
                "sha256": sha256_file(resolved_input),
            }
        )
        try:
            result = subprocess.run(
                ["ldd", str(executable)],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
                env=environment,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise HeadlessRenderRuntimeError(
                f"cannot inspect shared libraries for {executable}"
            ) from exc
        if "not found" in result.stdout or "not found" in result.stderr:
            raise HeadlessRenderRuntimeError(
                f"unresolved shared library for {executable}: {result.stdout}"
            )
        for line in result.stdout.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("linux-vdso"):
                continue
            if "=>" in stripped:
                candidate = stripped.split("=>", 1)[1].strip().split(maxsplit=1)[0]
            else:
                candidate = stripped.split(maxsplit=1)[0]
            if not candidate.startswith("/"):
                continue
            path = Path(candidate)
            if not path.is_file():
                raise HeadlessRenderRuntimeError(
                    f"resolved linked library is missing: {candidate}"
                )
            resolved = path.resolve()
            resolved_libraries[resolved.as_posix()] = {
                "path": path.as_posix(),
                "resolved_path": resolved.as_posix(),
                "bytes": resolved.stat().st_size,
                "sha256": sha256_file(resolved),
            }
    return {
        "inputs": sorted(input_records, key=lambda value: value["path"]),
        "resolved_libraries": sorted(
            resolved_libraries.values(), key=lambda value: value["resolved_path"]
        ),
    }


def environment_lock(
    *,
    runtime_root: Path,
    config_path: Path,
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    manifest_path = runtime_root.resolve() / "runtime_manifest.json"
    body = {
        "schema_version": LOCK_SCHEMA,
        "runtime_id": manifest["runtime_id"],
        "runtime_root": runtime_root.resolve().as_posix(),
        "runtime_manifest_path": manifest_path.as_posix(),
        "runtime_manifest_sha256": sha256_file(manifest_path),
        "runtime_payload_sha256": manifest["manifest_sha256"],
        "config_path": config_path.resolve().as_posix(),
        "config_sha256": sha256_file(config_path.resolve()),
        "host_linked_libraries": _linked_library_inventory(runtime_root, config),
    }
    return {**body, "lock_sha256": sha256_json(body)}


def verify_runtime(
    *, runtime_root: Path, config_path: Path, lock_path: Path | None = None
) -> dict[str, Any]:
    root = runtime_root.resolve()
    config = load_runtime_config(config_path)
    if root.name != config["runtime_id"]:
        raise HeadlessRenderRuntimeError(
            "headless-render runtime root must end with the pinned runtime ID"
        )
    manifest = _runtime_manifest(root)
    expected_body = _runtime_body(
        runtime_root=root, config_path=config_path, config=config
    )
    expected = {**expected_body, "manifest_sha256": sha256_json(expected_body)}
    if manifest != expected:
        raise HeadlessRenderRuntimeError("headless-render runtime contents changed")
    lock = environment_lock(
        runtime_root=root,
        config_path=config_path,
        manifest=manifest,
        config=config,
    )
    if lock_path is not None:
        observed = _read_object(lock_path.resolve())
        if observed != lock:
            raise HeadlessRenderRuntimeError("headless-render environment lock changed")
    return lock


def _publish_runtime(stage: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(
            f"refusing to replace immutable headless-render runtime: {destination}"
        )
    os.replace(stage, destination)


def provision_runtime(
    *,
    runtime_root: Path,
    config_path: Path,
    lock_path: Path,
) -> dict[str, Any]:
    root = runtime_root.resolve()
    config_path = config_path.resolve()
    lock_path = lock_path.resolve()
    config = load_runtime_config(config_path)
    if root.name != config["runtime_id"]:
        raise HeadlessRenderRuntimeError(
            "headless-render runtime root must end with the pinned runtime ID"
        )
    if root.exists():
        lock = verify_runtime(
            runtime_root=root,
            config_path=config_path,
            lock_path=lock_path if lock_path.is_file() else None,
        )
        if lock_path.is_file():
            return lock
        _atomic_write_json(lock_path, lock)
        return lock
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{root.name}.stage.", dir=root.parent))
    try:
        packages_dir = stage / "packages"
        rootfs = stage / "rootfs"
        packages_dir.mkdir()
        rootfs.mkdir()
        for package in config["packages"]:
            destination = packages_dir / package["filename"]
            _download(package["url"], destination)
            if sha256_file(destination) != package["sha256"]:
                raise HeadlessRenderRuntimeError(
                    f"downloaded package digest mismatch: {package['filename']}"
                )
            try:
                subprocess.run(
                    ["dpkg-deb", "-x", str(destination), str(rootfs)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise HeadlessRenderRuntimeError(
                    f"cannot extract package: {package['filename']}"
                ) from exc
        source_xvfb = rootfs / "usr/bin/Xvfb"
        patched_xvfb = rootfs / "usr/bin/Xvfb.cadengbench"
        if not source_xvfb.is_file():
            raise HeadlessRenderRuntimeError(
                "Xvfb package did not contain usr/bin/Xvfb"
            )
        patched_xvfb.write_bytes(
            patch_xvfb_binary(source_xvfb.read_bytes(), list(config["patches"]))
        )
        patched_xvfb.chmod(0o755)
        source_xvfb.unlink()
        managed_body = {
            "schema_version": MANAGED_SCHEMA,
            "runtime_id": config["runtime_id"],
            "config_sha256": sha256_file(config_path),
        }
        _atomic_write_json(
            stage / "managed_runtime.json",
            {**managed_body, "marker_sha256": sha256_json(managed_body)},
        )
        body = _runtime_body(runtime_root=stage, config_path=config_path, config=config)
        body["runtime_root"] = root.as_posix()
        manifest = {**body, "manifest_sha256": sha256_json(body)}
        _atomic_write_json(stage / "runtime_manifest.json", manifest)
        try:
            _publish_runtime(stage, root)
        except FileExistsError:
            verify_runtime(runtime_root=root, config_path=config_path)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    lock = verify_runtime(runtime_root=root, config_path=config_path)
    _atomic_write_json(lock_path, lock)
    return lock
