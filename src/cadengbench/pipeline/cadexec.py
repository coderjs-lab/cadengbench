"""Parent-side interface to isolated CadQuery replay."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from .integrity import advisory_lock
from .io import read_json, sha256_file, sha256_json, write_json
from .temporary import resilient_temporary_directory


class GeometryInspectionError(RuntimeError):
    """Known STEP/CAD-kernel inspection failure, not a Python program defect."""

    def __init__(
        self,
        message: str,
        *,
        failure_kind: str = "geometry_inspection_error",
        retryable_with_recovery_profile: bool = False,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_kind = failure_kind
        self.retryable_with_recovery_profile = retryable_with_recovery_profile
        self.evidence = dict(evidence or {})


def _isolated_cad_worker_environment(root: Path) -> dict[str, str]:
    """Return a minimal non-secret environment that OCP can initialize in."""

    home = root / "home"
    temporary = root / "tmp"
    home.mkdir(parents=True, exist_ok=True)
    temporary.mkdir(parents=True, exist_ok=True)
    return {
        "PATH": str(Path(sys.executable).parent),
        "HOME": str(home),
        "TMPDIR": str(temporary),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "TBB_NUM_THREADS": "1",
    }


def _is_geometry_backend_error(exc: Exception) -> bool:
    module = type(exc).__module__
    return isinstance(
        exc, (OSError, RuntimeError, StopIteration, ValueError)
    ) or module.startswith(("OCP.", "cadquery."))


def run_cadquery_source(
    source_path: Path,
    step_path: Path,
    report_path: Path,
    *,
    timeout_seconds: int = 120,
    memory_mb: int = 4096,
) -> dict[str, Any]:
    source_path = source_path.resolve(strict=True)
    step_path = step_path.resolve()
    report_path = report_path.resolve()
    if len({source_path, step_path, report_path}) != 3:
        raise ValueError("CadQuery source, STEP, and report paths must be distinct")
    step_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("_cad_worker.py")
    lock_identity = sha256_json(
        {"step_path": step_path.as_posix(), "report_path": report_path.as_posix()}
    )
    lock_path = report_path.parent / f".cadquery-{lock_identity}.lock"
    with advisory_lock(lock_path):
        source_hash = sha256_file(source_path)
        source_bytes = source_path.stat().st_size
        with (
            resilient_temporary_directory(
                prefix=f".{step_path.name}.pending-", dir=step_path.parent
            ) as step_temporary,
            resilient_temporary_directory(
                prefix=f".{report_path.name}.pending-", dir=report_path.parent
            ) as report_temporary,
        ):
            temporary_step = Path(step_temporary) / step_path.name
            temporary_report = Path(report_temporary) / report_path.name
            worker_environment = _isolated_cad_worker_environment(
                Path(report_temporary) / "environment"
            )
            command = [
                sys.executable,
                "-I",
                str(worker),
                "--source",
                str(source_path),
                "--step",
                str(temporary_step),
                "--report",
                str(temporary_report),
                "--cpu-seconds",
                str(max(1, timeout_seconds - 5)),
                "--memory-mb",
                str(memory_mb),
            ]
            try:
                completed = subprocess.run(
                    command,
                    cwd=source_path.parent,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                    env=worker_environment,
                )
            except subprocess.TimeoutExpired as exc:
                stdout = (
                    exc.stdout.decode(errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                stderr = (
                    exc.stderr.decode(errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                return {
                    "status": "failed",
                    "failure_kind": "timeout",
                    "returncode": None,
                    "stdout": stdout[-4000:],
                    "stderr": stderr[-4000:],
                    "timeout_seconds": timeout_seconds,
                    "published": False,
                }
            if completed.returncode != 0:
                return {
                    "status": "failed",
                    "failure_kind": "worker_process_exit",
                    "returncode": completed.returncode,
                    "stdout": completed.stdout[-4000:],
                    "stderr": completed.stderr[-4000:],
                    "published": False,
                }
            if not temporary_report.is_file() or not temporary_step.is_file():
                return {
                    "status": "failed",
                    "failure_kind": "worker_output_missing",
                    "returncode": completed.returncode,
                    "stdout": completed.stdout[-4000:],
                    "stderr": "CadQuery worker returned without report or STEP output",
                    "published": False,
                }
            try:
                report = read_json(temporary_report)
            except (OSError, ValueError) as exc:
                return {
                    "status": "failed",
                    "failure_kind": "worker_report_invalid",
                    "returncode": completed.returncode,
                    "stdout": completed.stdout[-4000:],
                    "stderr": str(exc),
                    "published": False,
                }
            if not isinstance(report, dict) or report.get("status") != "success":
                return {
                    "status": "failed",
                    "failure_kind": "worker_report_unsuccessful",
                    "returncode": completed.returncode,
                    "stdout": completed.stdout[-4000:],
                    "stderr": "CadQuery worker report was not successful",
                    "published": False,
                }
            if (
                source_path.stat().st_size != source_bytes
                or sha256_file(source_path) != source_hash
            ):
                return {
                    "status": "failed",
                    "failure_kind": "source_changed_during_execution",
                    "returncode": completed.returncode,
                    "stdout": completed.stdout[-4000:],
                    "stderr": "CadQuery source changed during isolated execution",
                    "published": False,
                }
            step_hash = sha256_file(temporary_step)
            step_bytes = temporary_step.stat().st_size
            report["returncode"] = completed.returncode
            report["stdout"] = completed.stdout[-4000:]
            report["stderr"] = completed.stderr[-4000:]
            report["published"] = True
            report["isolation"] = {
                "mode": "python_isolated_subprocess_restricted_builtins_resource_limits",
                "network": "socket_disabled_in_child",
                "production_security_status": (
                    "requires_container_or_job_sandbox_for_untrusted_inputs"
                ),
            }
            report["execution_identity"] = {
                "source_sha256": source_hash,
                "source_bytes": source_bytes,
                "step_sha256": step_hash,
                "step_bytes": step_bytes,
                "timeout_seconds": timeout_seconds,
                "memory_mb": memory_mb,
            }
            write_json(temporary_report, report)
            os.replace(temporary_step, step_path)
            _fsync_output_directory(step_path.parent)
            os.replace(temporary_report, report_path)
            _fsync_output_directory(report_path.parent)
            return report


def _fsync_output_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _shape_stats_in_process(step_path: Path) -> dict[str, Any]:
    try:
        import cadquery as cq
        from OCP.BRepCheck import BRepCheck_Analyzer

        shape = cq.importers.importStep(str(step_path)).val()
        solids = list(shape.Solids())
        if not solids:
            raise GeometryInspectionError("STEP contains no solids")
        solid_volumes = [abs(float(solid.Volume())) for solid in solids]
        solid_areas = [float(solid.Area()) for solid in solids]
        if not all(
            math.isfinite(value) and value > 0.0 for value in solid_volumes
        ) or not all(math.isfinite(value) and value > 0.0 for value in solid_areas):
            raise GeometryInspectionError(
                "STEP contains a non-positive or non-finite solid measurement"
            )
        bbox = shape.BoundingBox()
        ordinary = BRepCheck_Analyzer(shape.wrapped, True, False, False)
        exact = BRepCheck_Analyzer(shape.wrapped, True, False, True)
        return {
            "solid_valid": bool(shape.isValid())
            and all(solid.isValid() for solid in solids),
            "ordinary_brep_valid": bool(ordinary.IsValid()),
            "exact_brep_valid": bool(exact.IsValid()),
            "solid_count": len(solids),
            "face_count": len(shape.Faces()),
            "edge_count": len(shape.Edges()),
            "volume": sum(solid_volumes),
            "surface_area": sum(solid_areas),
            "bbox": {
                "xmin": float(bbox.xmin),
                "ymin": float(bbox.ymin),
                "zmin": float(bbox.zmin),
                "xmax": float(bbox.xmax),
                "ymax": float(bbox.ymax),
                "zmax": float(bbox.zmax),
            },
        }
    except Exception as exc:
        if not _is_geometry_backend_error(exc):
            raise
        raise GeometryInspectionError(
            f"STEP geometry inspection failed for {step_path}: {exc}"
        ) from exc


def _run_geometry_inspection(
    *,
    operation: str,
    step_path: Path,
    axis: list[float] | None = None,
    timeout_seconds: int = 60,
    memory_mb: int = 4096,
) -> dict[str, Any]:
    if timeout_seconds < 2 or memory_mb < 256:
        raise ValueError("geometry inspection resource limits are invalid")
    with resilient_temporary_directory(prefix="cadengbench_geometry_") as temporary:
        worker_root = Path(temporary)
        report_path = worker_root / "report.json"
        working_directory = worker_root / "work"
        working_directory.mkdir()
        command = [
            sys.executable,
            "-m",
            "cadengbench.pipeline._geometry_worker",
            "--operation",
            operation,
            "--step",
            str(step_path.resolve()),
            "--report",
            str(report_path),
            "--cpu-seconds",
            str(max(1, timeout_seconds - 5)),
            "--memory-mb",
            str(memory_mb),
        ]
        if axis is not None:
            command.extend(["--axis-json", json.dumps(axis)])
        environment = _isolated_cad_worker_environment(worker_root / "environment")
        source_root = str(Path(__file__).resolve().parents[2])
        environment["PYTHONPATH"] = source_root
        try:
            completed = subprocess.run(
                command,
                cwd=working_directory,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                env=environment,
            )
        except subprocess.TimeoutExpired as exc:
            raise GeometryInspectionError(
                f"bounded {operation} inspection timed out for {step_path}",
                failure_kind="timeout",
                retryable_with_recovery_profile=True,
                evidence={"timeout_seconds": timeout_seconds},
            ) from exc
        if not report_path.is_file():
            message = (
                f"isolated {operation} worker exited without a report: "
                f"returncode={completed.returncode}, stderr={completed.stderr[-2000:]}"
            )
            if completed.returncode == 70:
                raise RuntimeError(message)
            memory_failure = completed.returncode in {-9, 137}
            raise GeometryInspectionError(
                message,
                failure_kind=(
                    "memory_exhaustion" if memory_failure else "worker_process_exit"
                ),
                retryable_with_recovery_profile=memory_failure,
                evidence={
                    "returncode": completed.returncode,
                    "stderr": completed.stderr[-2000:],
                    "memory_mb": memory_mb,
                },
            )
        report = read_json(report_path)
        if not isinstance(report, dict):
            raise RuntimeError("isolated geometry worker report is not an object")
        if report.get("status") != "success" or completed.returncode != 0:
            message = (
                f"isolated {operation} inspection failed for {step_path}: "
                f"{report.get('failure_kind')}: {report.get('message')}"
            )
            if (
                report.get("failure_kind") == "internal_worker_error"
                or report.get("expected_geometry_failure") is False
                or completed.returncode == 70
            ):
                raise RuntimeError(message)
            diagnostic = str(report.get("message") or "").lower()
            memory_failure = report.get("failure_kind") == "memory_exhaustion" or any(
                marker in diagnostic
                for marker in (
                    "memoryerror",
                    "std::bad_alloc",
                    "cannot allocate memory",
                    "out of memory",
                )
            )
            raise GeometryInspectionError(
                message,
                failure_kind=(
                    "memory_exhaustion"
                    if memory_failure
                    else str(report.get("failure_kind") or "geometry_inspection_error")
                ),
                retryable_with_recovery_profile=memory_failure,
                evidence={
                    "returncode": completed.returncode,
                    "failure_kind": report.get("failure_kind"),
                    "exception_type": report.get("exception_type"),
                    "message": report.get("message"),
                    "memory_mb": memory_mb,
                },
            )
        result = report.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("isolated geometry worker omitted its result object")
        return result


def shape_stats(
    step_path: Path,
    *,
    timeout_seconds: int = 60,
    memory_mb: int = 4096,
) -> dict[str, Any]:
    """Inspect one STEP in an isolated, resource-bounded OCCT worker."""

    return _run_geometry_inspection(
        operation="shape_stats",
        step_path=step_path,
        timeout_seconds=timeout_seconds,
        memory_mb=memory_mb,
    )


def directional_extent_stats(
    step_path: Path,
    axis: list[float],
    *,
    timeout_seconds: int = 60,
    memory_mb: int = 4096,
) -> dict[str, Any]:
    """Measure a STEP directional extent in the same isolated worker."""

    return _run_geometry_inspection(
        operation="directional_extent",
        step_path=step_path,
        axis=axis,
        timeout_seconds=timeout_seconds,
        memory_mb=memory_mb,
    )
