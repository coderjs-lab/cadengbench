"""Hash-verified materialization of a frozen pre-annotation selection."""

from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

from cadengbench.cadquery_ast import (
    call_name,
    numeric_literal_span,
    parse_cadquery_ast,
    replace_numeric_call_argument,
    walk_cadquery_ast,
)
from cadengbench.fusion360 import (
    EDIT_REPLAY_CONTRACT,
    INTERPRETATION_CONTRACT,
    NOMINAL_EQUIVALENT_STATE,
    OCC_RECONSTRUCTION_REPORT_FILENAME,
    OCC_RECONSTRUCTION_STEP_FILENAME,
    RECONSTRUCTION_CONTRACT,
    RECONSTRUCTION_REPORT_VERSION,
    SOURCE_LENGTH_TO_MM,
    FusionReconstructionError,
    analyze_history_support,
    measure_directional_extent_from_step,
    run_fusion360_occ_reconstruction,
)
from cadengbench.pipeline.cadexec import (
    GeometryInspectionError,
    run_cadquery_source,
    shape_stats,
)
from cadengbench.pipeline.config_builder import (
    build_pipeline_config,
    write_compiled_config,
)
from cadengbench.pipeline.io import sha256_file as pipeline_sha256_file, write_json
from cadengbench.pipeline.prompts import ROLE_SET_FUNCTIONAL_EDIT_INTENT_V2
from cadengbench.selection import audit_activated_selection
from cadengbench.selection.model import (
    atomic_write_jsonl,
    read_jsonl,
    sha256_file,
    sha256_json,
)
from cadengbench.selection.census_contract import verify_census_contract_integrity

from .catalog import build_bootstrap_catalog
from .admission_profiles import EXECUTION_PROFILE_BY_ID


IMAGE_FIELDS = ("view_0_png", "view_1_png", "view_2_png", "view_3_png", "composite_png")
SYNCHRONIZED_ARTIFACT_ROLES = (
    "canonical_step",
    "native_parametric_history",
    "source_preview",
    "source_metadata",
    "cadquery_source",
    "occ_reconstruction_step",
    "occ_reconstruction_report",
    "edit_binding_qualification",
    "admission_qualification",
)
CALL_PREFERENCE = (
    "hole",
    "circle",
    "rect",
    "box",
    "cylinder",
    "extrude",
    "cutBlind",
    "fillet",
    "chamfer",
    "shell",
)
EDIT_BINDING_QUALIFICATION_LIMIT = 128
EDIT_GEOMETRY_RELATIVE_TOLERANCE = 1e-9
STEP_ROUNDTRIP_RELATIVE_TOLERANCE = 1e-6
STEP_ROUNDTRIP_ABSOLUTE_TOLERANCE = 1e-6
ADMISSION_QUALIFICATION_SCHEMA_VERSION = (
    "cadengbench-p.runtime-admission-qualification.v3"
)
EDIT_BINDING_QUALIFICATION_SCHEMA_VERSION = (
    "cadengbench-p.edit-binding-qualification.v2"
)
MATERIALIZED_SOURCE_SCHEMA_VERSION = "cadengbench-p.materialized-source.v1"
MATERIALIZATION_READINESS_VERSION = "cadengbench-p.materialization-readiness.v1"
SYNCHRONIZED_ARTIFACT_CONTRACT_VERSION = (
    "cadengbench-p.synchronized-artifact-contract.v1"
)
MATERIALIZATION_RECORD_REQUIRED_FIELDS = frozenset(
    {
        "item_id",
        "source_key",
        "source_record_id",
        "input_dir",
        "canonical_step",
        "native_history",
        "edit_spec",
        "materialization_readiness",
        "artifact_hashes",
        "synchronized_artifact_contract",
        "selection_candidate_sha256",
        "selection_source_sha256",
        "materialization_status",
        "materialization_schema_version",
    }
)
MATERIALIZATION_ARTIFACT_ROLES = frozenset(
    {
        "canonical_step",
        "native_history",
        "source_row",
        "generated_replay_code",
        "occ_reconstruction_step",
        "occ_reconstruction_report",
        "source_preview",
        "edit_binding_qualification",
        "admission_qualification",
    }
)
SOURCE_REQUIRED_ARTIFACT_ROLES = {
    "benchcad": frozenset(
        {
            "canonical_step",
            "native_history",
            "source_row",
            "edit_binding_qualification",
            "admission_qualification",
        }
    ),
    "futurecad": frozenset(
        {"canonical_step", "native_history", "generated_replay_code"}
    ),
    "fusion360": frozenset(
        {
            "canonical_step",
            "native_history",
            "occ_reconstruction_step",
            "occ_reconstruction_report",
            "source_preview",
            "edit_binding_qualification",
            "admission_qualification",
        }
    ),
}


class AdmissionCandidateRejected(ValueError):
    """Expected per-candidate admission failure, distinct from a pipeline defect."""

    def __init__(
        self,
        message: str,
        *,
        rejection_class: str,
        retryable_with_recovery_profile: bool = False,
        evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.rejection_class = rejection_class
        self.retryable_with_recovery_profile = retryable_with_recovery_profile
        self.evidence = dict(evidence) if evidence is not None else None


CONTRACT_ROLE_TO_ARTIFACT_ROLE = {
    "canonical_step": "canonical_step",
    "native_parametric_history": "native_history",
    "source_preview": "source_preview",
    "source_metadata": "source_row",
    "cadquery_source": "native_history",
    "occ_reconstruction_step": "occ_reconstruction_step",
    "occ_reconstruction_report": "occ_reconstruction_report",
    "edit_binding_qualification": "edit_binding_qualification",
    "admission_qualification": "admission_qualification",
}
AVAILABLE_ARTIFACT_STATUS = "available"
UNAVAILABLE_ARTIFACT_STATUSES = frozenset(
    {"source_absent", "unsupported", "not_applicable"}
)


class _MaterializationSelectionMismatch(RuntimeError):
    pass


class _MaterializationRecordInvalid(RuntimeError):
    pass


def _read_selected(selection_path: Path) -> list[dict[str, Any]]:
    values = list(read_jsonl(selection_path))
    if not values:
        raise ValueError("selected item manifest is empty")
    return values


def _resolve_manifest_artifact(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    path_field: str,
    hash_field: str,
    *,
    artifact_root: Path | None = None,
) -> Path:
    raw = manifest.get(path_field)
    expected = manifest.get(hash_field)
    if not isinstance(raw, str) or not isinstance(expected, str):
        raise ValueError(
            f"selection manifest lacks frozen {path_field}/{hash_field} fields"
        )
    path = Path(raw)
    if not path.is_absolute():
        base = (
            artifact_root.resolve()
            if artifact_root is not None
            else manifest_path.parent
        )
        path = (base / path).resolve()
        if artifact_root is not None:
            try:
                path.relative_to(base)
            except ValueError as exc:
                raise ValueError(
                    f"frozen selection artifact escapes artifact root: {path_field}"
                ) from exc
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(
            f"frozen selection artifact is missing or changed: {path_field}"
        )
    return path


def _write_stable_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != value:
            raise FileExistsError(
                f"refusing to replace changed frozen artifact: {path}"
            )
        return
    write_json(path, dict(value))


def _write_stable_jsonl(path: Path, values: Sequence[Mapping[str, Any]]) -> None:
    expected = [dict(value) for value in values]
    if path.is_file():
        if list(read_jsonl(path)) != expected:
            raise FileExistsError(
                f"refusing to replace changed frozen artifact: {path}"
            )
        return
    atomic_write_jsonl(path, expected, exclusive=True)


def verify_frozen_selection(
    manifest_path: Path, *, artifact_root: Path | None = None
) -> tuple[dict[str, Any], Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen_before_annotation":
        raise ValueError("selection manifest is not frozen_before_annotation")
    if manifest.get("schema_version") != (
        "cadengbench-p.preannotation-selection-manifest.v2"
    ):
        raise ValueError("selection manifest lacks the reusable-census contract")
    digest = manifest.get("manifest_sha256")
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if digest != sha256_json(body):
        raise ValueError("selection manifest digest mismatch")
    selected_path = _resolve_manifest_artifact(
        manifest_path,
        manifest,
        "selected_items_path",
        "selected_items_sha256",
        artifact_root=artifact_root,
    )
    records = _read_selected(selected_path)
    if len(records) != int(manifest["target_size"]):
        raise ValueError("frozen selected item count does not match target_size")
    for path_field, hash_field in (
        ("policy_path", "policy_sha256"),
        ("census_path", "census_sha256"),
        ("census_contract_path", "census_contract_sha256"),
        ("qualification_manifest_path", "qualification_manifest_sha256"),
        ("selection_report_path", "selection_report_sha256"),
        ("split_manifest_path", "split_manifest_sha256"),
        ("materialization_plan_path", "materialization_plan_sha256"),
        (
            "materialization_shared_reserve_pools_path",
            "materialization_shared_reserve_pools_sha256",
        ),
    ):
        if (
            path_field == "materialization_shared_reserve_pools_path"
            and path_field not in manifest
        ):
            continue
        if path_field == "qualification_manifest_path" and path_field not in manifest:
            continue
        _resolve_manifest_artifact(
            manifest_path,
            manifest,
            path_field,
            hash_field,
            artifact_root=artifact_root,
        )
    census_path = _resolve_manifest_artifact(
        manifest_path,
        manifest,
        "census_path",
        "census_sha256",
        artifact_root=artifact_root,
    )
    census_contract_path = _resolve_manifest_artifact(
        manifest_path,
        manifest,
        "census_contract_path",
        "census_contract_sha256",
        artifact_root=artifact_root,
    )
    verify_census_contract_integrity(
        census_contract_path,
        census_path=census_path,
    )
    policy_path = _resolve_manifest_artifact(
        manifest_path,
        manifest,
        "policy_path",
        "policy_sha256",
        artifact_root=artifact_root,
    )
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if (
        policy.get("schema_version") == "cadengbench-p.selection-policy.v2"
        and "qualification_manifest_path" not in manifest
    ):
        raise ValueError(
            "selection-policy v2 manifest lacks frozen runtime qualification"
        )
    if "source_staging_manifest_path" in manifest:
        _resolve_manifest_artifact(
            manifest_path,
            manifest,
            "source_staging_manifest_path",
            "source_staging_manifest_sha256",
            artifact_root=artifact_root,
        )
    return manifest, selected_path


def load_materialization_plan(
    manifest_path: Path, *, artifact_root: Path | None = None
) -> list[dict[str, Any]]:
    manifest, selected_path = verify_frozen_selection(
        manifest_path, artifact_root=artifact_root
    )
    raw_path = manifest.get("materialization_plan_path")
    if raw_path is None:
        return [
            {
                "schema_version": "cadengbench-p.materialization-slot.v1",
                "item_id": value["item_id"],
                "selection_rank": value["selection_rank"],
                "candidate_count": 1,
                "candidates": [value],
                "llm_features_used": False,
            }
            for value in _read_selected(selected_path)
        ]
    path = _resolve_manifest_artifact(
        manifest_path,
        manifest,
        "materialization_plan_path",
        "materialization_plan_sha256",
        artifact_root=artifact_root,
    )
    plans = list(read_jsonl(path))
    if len(plans) != int(manifest["target_size"]):
        raise ValueError(
            "materialization plan does not contain exactly target_size slots"
        )
    plans.sort(key=lambda value: int(value["selection_rank"]))
    if [int(value["selection_rank"]) for value in plans] != list(
        range(1, len(plans) + 1)
    ):
        raise ValueError("materialization plan selection ranks are not contiguous")
    return plans


def _load_benchcad_row(root: Path, locator: Mapping[str, Any]) -> dict[str, Any]:
    path = root / str(locator["path"])
    kind = locator["format"]
    if kind == "json":
        value = json.loads(path.read_text(encoding="utf-8"))
    elif kind == "jsonl":
        target = int(locator["row_index"])
        with path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index == target:
                    value = json.loads(line)
                    break
            else:
                raise IndexError(f"BenchCAD JSONL row does not exist: {path}:{target}")
    elif kind == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "BenchCAD parquet materialization requires pyarrow"
            ) from exc
        table = pq.ParquetFile(path).read_row_group(int(locator["row_group"]))
        value = table.slice(int(locator["row_index"]), 1).to_pylist()[0]
    else:
        raise ValueError(f"unsupported BenchCAD source locator: {kind}")
    if not isinstance(value, dict) or not isinstance(value.get("code"), str):
        raise ValueError("BenchCAD source row does not contain CadQuery code")
    return value


def _verify_benchcad_source(
    root: Path, locator: Mapping[str, Any], row: Mapping[str, Any], expected: str
) -> None:
    path = root / str(locator["path"])
    kind = locator["format"]
    if kind == "json":
        observed = sha256_file(path)
    elif kind == "jsonl":
        target = int(locator["row_index"])
        with path.open("rb") as handle:
            for index, line in enumerate(handle):
                if index == target:
                    # The census hashes the original UTF-8 line, including its newline.
                    observed = hashlib.sha256(line).hexdigest()
                    break
            else:
                raise IndexError(f"BenchCAD JSONL row does not exist: {path}:{target}")
    elif kind == "parquet":
        stable = {key: value for key, value in row.items() if key not in IMAGE_FIELDS}
        observed = sha256_json(stable)
    else:
        raise ValueError(f"unsupported BenchCAD source locator: {kind}")
    if observed != expected:
        raise ValueError("BenchCAD source changed after deterministic selection")


def _write_image(value: Any, destination: Path, root: Path) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if value is None:
        return False
    if isinstance(value, Mapping):
        if isinstance(value.get("bytes"), (bytes, bytearray)):
            destination.write_bytes(bytes(value["bytes"]))
            return True
        if isinstance(value.get("path"), str):
            source = Path(value["path"])
            if not source.is_absolute():
                source = root / source
            if source.is_file():
                shutil.copy2(source, destination)
                return True
    if isinstance(value, (bytes, bytearray)):
        destination.write_bytes(bytes(value))
        return True
    if hasattr(value, "save"):
        value.save(destination)
        return True
    return False


class _NumericCallCollector:
    def __init__(self) -> None:
        self.occurrences: dict[str, int] = {}
        self.candidates: list[dict[str, Any]] = []

    def consume(self, node: ast.Call) -> None:
        name = call_name(node)
        occurrence = self.occurrences.get(name, 0)
        self.occurrences[name] = occurrence + 1
        for index, argument in enumerate(node.args):
            if (
                isinstance(argument, ast.Constant)
                and isinstance(argument.value, (int, float))
                and not isinstance(argument.value, bool)
            ):
                value = float(argument.value)
                if math.isfinite(value) and value != 0:
                    self.candidates.append(
                        {
                            "call": name,
                            "occurrence": occurrence,
                            "argument_index": index,
                            "base_value": value,
                            "source_pointer": f"line:{argument.lineno}:col:{argument.col_offset}",
                            "source_span": numeric_literal_span(argument),
                        }
                    )


def _target_values(base: float) -> tuple[float, list[float]]:
    magnitude = abs(base)
    if magnitude == 0:
        raise ValueError("zero-valued bindings cannot define a two-sided edit probe")
    # Keep both probes on the same side of zero. Small source dimensions would
    # otherwise be turned into sign-changing or zero-length CAD operations.
    delta = max(magnitude * 0.1, min(0.1, magnitude * 0.25))
    target = base + delta if base >= 0 else base - delta
    probe = base - delta if base >= 0 else base + delta
    return float(f"{target:.8g}"), [float(f"{probe:.8g}"), float(f"{target:.8g}")]


def _mutate_materialization_cadquery(
    code: str, binding: Mapping[str, Any], value: float
) -> str:
    return replace_numeric_call_argument(code, binding, value)


def _report_geometry_changed(
    baseline: Mapping[str, Any], edited: Mapping[str, Any]
) -> bool:
    if edited.get("status") != "success" or edited.get("solid_valid") is not True:
        return False
    base_volume = float(baseline.get("volume") or 0.0)
    edited_volume = float(edited.get("volume") or 0.0)
    volume_changed = abs(edited_volume - base_volume) > max(
        1e-8, abs(base_volume) * EDIT_GEOMETRY_RELATIVE_TOLERANCE
    )
    baseline_bbox = baseline.get("bbox")
    edited_bbox = edited.get("bbox")
    bbox_changed = not (
        isinstance(baseline_bbox, Mapping)
        and isinstance(edited_bbox, Mapping)
        and set(baseline_bbox) == set(edited_bbox)
        and all(
            math.isclose(
                float(baseline_bbox[key]),
                float(edited_bbox[key]),
                rel_tol=EDIT_GEOMETRY_RELATIVE_TOLERANCE,
                abs_tol=1e-8,
            )
            for key in baseline_bbox
        )
    )
    return bool(volume_changed or bbox_changed)


def _probe_is_robust_edit(
    baseline: Mapping[str, Any], edited: Mapping[str, Any]
) -> bool:
    return bool(
        edited.get("status") == "success"
        and edited.get("solid_valid") is True
        and float(edited.get("volume") or 0.0) > 0.0
        and float(baseline.get("volume") or 0.0) > 0.0
        and int(edited.get("solid_count") or 0) == int(baseline.get("solid_count") or 0)
        and _report_geometry_changed(baseline, edited)
    )


def _geometry_report_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": report.get("status"),
        "solid_valid": report.get("solid_valid"),
        "solid_count": report.get("solid_count"),
        "face_count": report.get("face_count"),
        "edge_count": report.get("edge_count"),
        "volume": report.get("volume"),
        "surface_area": report.get("surface_area"),
        "bbox": report.get("bbox"),
    }


def _bounded_failure_evidence(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": report.get("status"),
        "failure_kind": report.get("failure_kind"),
        "exception_type": report.get("exception_type"),
        "message": str(report.get("message") or "")[:1000] or None,
        "returncode": report.get("returncode"),
        "timeout_seconds": report.get("timeout_seconds"),
        "stderr": str(report.get("stderr") or "")[-2000:] or None,
        "stdout": str(report.get("stdout") or "")[-1000:] or None,
    }


def _report_failure_contract(
    report: Mapping[str, Any], *, structural_class: str
) -> dict[str, Any] | None:
    if report.get("status") == "success":
        return None
    failure_kind = str(report.get("failure_kind") or "unknown")
    returncode = report.get("returncode")
    if (
        failure_kind
        in {"internal_worker_error", "worker_process_exit_with_success_report"}
        or report.get("expected_candidate_failure") is False
        or returncode == 70
    ):
        raise RuntimeError(
            "isolated CAD worker reported an internal implementation failure: "
            f"{_bounded_failure_evidence(report)}"
        )
    diagnostic = " ".join(
        str(report.get(field) or "")
        for field in ("exception_type", "message", "stderr", "stdout")
    ).lower()
    if failure_kind == "timeout" or returncode == -24:
        rejection_class = "bounded_runtime_timeout"
        retryable = True
    elif returncode in {-9, 137} or any(
        marker in diagnostic
        for marker in (
            "memoryerror",
            "std::bad_alloc",
            "cannot allocate memory",
            "out of memory",
            "oom-kill",
        )
    ):
        rejection_class = "bounded_runtime_memory_exhaustion"
        retryable = True
    elif returncode in {-11, 139}:
        rejection_class = "runtime_kernel_incompatible"
        retryable = False
    else:
        rejection_class = structural_class
        retryable = False
    return {
        "rejection_class": rejection_class,
        "retryable_with_recovery_profile": retryable,
        "evidence": _bounded_failure_evidence(report),
    }


def _raise_failed_report(
    report: Mapping[str, Any], *, context: str, structural_class: str
) -> None:
    failure = _report_failure_contract(report, structural_class=structural_class)
    if failure is None:
        return
    raise AdmissionCandidateRejected(
        f"{context}: {failure['evidence']}",
        rejection_class=str(failure["rejection_class"]),
        retryable_with_recovery_profile=bool(
            failure["retryable_with_recovery_profile"]
        ),
        evidence=failure["evidence"],
    )


def _close_measurement(left: Any, right: Any) -> bool:
    if not isinstance(left, (int, float)) or isinstance(left, bool):
        return False
    if not isinstance(right, (int, float)) or isinstance(right, bool):
        return False
    return math.isclose(
        float(left),
        float(right),
        rel_tol=STEP_ROUNDTRIP_RELATIVE_TOLERANCE,
        abs_tol=STEP_ROUNDTRIP_ABSOLUTE_TOLERANCE,
    )


_GEOMETRY_MEASUREMENT_FIELDS = frozenset({"volume", "surface_area"})
_BBOX_MEASUREMENT_FIELDS = frozenset(
    {"xmin", "ymin", "zmin", "xmax", "ymax", "zmax"}
)
_BREP_LENGTH_MEASUREMENT_FIELDS = frozenset(
    {"minimum_projection_mm", "maximum_projection_mm", "extent_mm"}
)
ADMISSION_MEASUREMENT_MAX_ULPS = 64
ADMISSION_EXTENSIVE_ABSOLUTE_TOLERANCE = 1e-9
ADMISSION_LENGTH_ABSOLUTE_TOLERANCE = 1e-10


def _admission_measurement_kind(path: tuple[str | int, ...]) -> str | None:
    """Classify explicitly enumerated OCCT-derived admission measurements."""

    geometry_suffix: tuple[str | int, ...] | None = None
    if path[:1] == ("nominal_geometry",):
        geometry_suffix = path[1:]
    elif path[:2] == ("step_roundtrip", "geometry"):
        geometry_suffix = path[2:]
    elif (
        len(path) >= 6
        and path[:3] == ("edit_binding", "selected", "probe_reports")
        and isinstance(path[3], int)
        and path[4:6] == ("step_roundtrip", "geometry")
    ):
        geometry_suffix = path[6:]

    if geometry_suffix is not None:
        if geometry_suffix in {
            (field,) for field in _GEOMETRY_MEASUREMENT_FIELDS
        }:
            return "extensive"
        if (
            len(geometry_suffix) == 2
            and geometry_suffix[0] == "bbox"
            and geometry_suffix[1] in _BBOX_MEASUREMENT_FIELDS
        ):
            return "length"
        return None

    probe_prefix = ("edit_binding", "selected", "probe_reports")
    if (
        len(path) == 6
        and path[:3] == probe_prefix
        and isinstance(path[3], int)
        and (
            (
                path[4] == "binding_measured_values_mm"
                and isinstance(path[5], int)
            )
            or (
                path[4] == "brep_measurement"
                and path[5] in _BREP_LENGTH_MEASUREMENT_FIELDS
            )
        )
    ):
        return "length"

    operation_trace_prefix = ("reconstruction_qualification", "operation_trace")
    if (
        len(path) in {4, 5}
        and path[:2] == operation_trace_prefix
        and isinstance(path[2], int)
        and (
            path[3:] == ("tool_volume_mm3",)
            or path[3:] == ("profile_diagnostics", "tool_volume_mm3")
        )
    ):
        return "extensive"
    return None


def _close_admission_measurement(left: Any, right: Any, *, kind: str) -> bool:
    if not isinstance(left, (int, float)) or isinstance(left, bool):
        return False
    if not isinstance(right, (int, float)) or isinstance(right, bool):
        return False
    left_float = float(left)
    right_float = float(right)
    if not math.isfinite(left_float) or not math.isfinite(right_float):
        return False
    ulp_tolerance = ADMISSION_MEASUREMENT_MAX_ULPS * max(
        math.ulp(left_float),
        math.ulp(right_float),
    )
    if kind == "length":
        return abs(left_float - right_float) <= max(
            ADMISSION_LENGTH_ABSOLUTE_TOLERANCE,
            ulp_tolerance,
        )
    if kind != "extensive":
        raise ValueError(f"unsupported admission measurement kind: {kind}")
    return abs(left_float - right_float) <= max(
        ADMISSION_EXTENSIVE_ABSOLUTE_TOLERANCE,
        ulp_tolerance,
    )


def _format_admission_path(path: tuple[str | int, ...]) -> str:
    rendered = "$"
    for part in path:
        rendered += f"[{part}]" if isinstance(part, int) else f".{part}"
    return rendered


def _admission_qualification_differences(
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
    *,
    limit: int = 16,
) -> list[str]:
    """Compare frozen admission evidence without treating OCCT jitter as drift.

    Only explicitly enumerated geometry/readback measurements receive the
    existing STEP round-trip tolerance. Keys, sequence shape, types, source
    hashes, contracts, topology counts, parameters, bindings, and decisions
    remain exact.
    """

    differences: list[str] = []

    def add(path: tuple[str | int, ...], detail: str) -> None:
        if len(differences) < limit:
            differences.append(f"{_format_admission_path(path)}: {detail}")

    def compare(left: Any, right: Any, path: tuple[str | int, ...]) -> None:
        if len(differences) >= limit:
            return
        if isinstance(left, Mapping):
            if not isinstance(right, Mapping):
                add(path, f"expected mapping, observed {type(right).__name__}")
                return
            left_keys = set(left)
            right_keys = set(right)
            for key in sorted(left_keys - right_keys, key=str):
                add(path + (str(key),), "missing observed key")
            for key in sorted(right_keys - left_keys, key=str):
                add(path + (str(key),), "unexpected observed key")
            for key in sorted(left_keys & right_keys, key=str):
                compare(left[key], right[key], path + (str(key),))
            return
        if isinstance(left, (list, tuple)):
            if type(right) is not type(left):
                add(path, f"expected {type(left).__name__}, observed {type(right).__name__}")
                return
            if len(left) != len(right):
                add(path, f"expected length {len(left)}, observed {len(right)}")
                return
            for index, (left_value, right_value) in enumerate(zip(left, right)):
                compare(left_value, right_value, path + (index,))
            return
        if type(left) is not type(right):
            add(path, f"expected type {type(left).__name__}, observed {type(right).__name__}")
            return
        measurement_kind = _admission_measurement_kind(path)
        if measurement_kind is not None:
            if not _close_admission_measurement(
                left,
                right,
                kind=measurement_kind,
            ):
                add(path, f"measurement {left!r} != {right!r} beyond tolerance")
            return
        if left != right:
            add(path, f"expected {left!r}, observed {right!r}")

    compare(expected, observed, ())
    return differences


def _step_roundtrip_qualification(
    baseline: Mapping[str, Any],
    step_path: Path,
    *,
    timeout_seconds: int,
    memory_mb: int,
) -> dict[str, Any]:
    try:
        observed = shape_stats(
            step_path,
            timeout_seconds=timeout_seconds,
            memory_mb=memory_mb,
        )
    except GeometryInspectionError as exc:
        return {
            "status": "failed",
            "qualified": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:1000],
            "failure_kind": exc.failure_kind,
            "retryable_with_recovery_profile": (exc.retryable_with_recovery_profile),
            "failure_evidence": exc.evidence,
        }
    baseline_bbox = baseline.get("bbox")
    observed_bbox = observed.get("bbox")
    bbox_qualified = bool(
        isinstance(baseline_bbox, Mapping)
        and isinstance(observed_bbox, Mapping)
        and set(baseline_bbox) == set(observed_bbox)
        and all(
            _close_measurement(baseline_bbox[key], observed_bbox[key])
            for key in baseline_bbox
        )
    )
    qualified = bool(
        observed.get("solid_valid") is True
        and float(observed.get("volume") or 0.0) > 0.0
        and float(baseline.get("volume") or 0.0) > 0.0
        and int(observed.get("solid_count") or 0)
        == int(baseline.get("solid_count") or 0)
        and _close_measurement(observed.get("volume"), baseline.get("volume"))
        and bbox_qualified
    )
    return {
        "status": "success",
        "qualified": qualified,
        "geometry": _geometry_report_summary(observed),
        "checks": {
            "valid_solid_set": observed.get("solid_valid") is True,
            "positive_volume": float(observed.get("volume") or 0.0) > 0.0,
            "solid_count_preserved": int(observed.get("solid_count") or 0)
            == int(baseline.get("solid_count") or 0),
            "volume_equivalent": _close_measurement(
                observed.get("volume"), baseline.get("volume")
            ),
            "bbox_equivalent": bbox_qualified,
        },
        "relative_tolerance": STEP_ROUNDTRIP_RELATIVE_TOLERANCE,
        "absolute_tolerance": STEP_ROUNDTRIP_ABSOLUTE_TOLERANCE,
    }


def _roundtrip_runtime_failure(
    roundtrip: Mapping[str, Any],
) -> dict[str, Any] | None:
    if roundtrip.get("retryable_with_recovery_profile") is not True:
        return None
    failure_kind = str(roundtrip.get("failure_kind") or "unknown")
    rejection_class = (
        "bounded_runtime_timeout"
        if failure_kind == "timeout"
        else "bounded_runtime_memory_exhaustion"
    )
    return {
        "rejection_class": rejection_class,
        "retryable_with_recovery_profile": True,
        "evidence": {
            "stage": "step_roundtrip_geometry_inspection",
            "failure_kind": failure_kind,
            "details": roundtrip.get("failure_evidence"),
            "error": roundtrip.get("error"),
        },
    }


def _raise_unqualified_roundtrip(roundtrip: Mapping[str, Any], *, context: str) -> None:
    runtime_failure = _roundtrip_runtime_failure(roundtrip)
    raise AdmissionCandidateRejected(
        context,
        rejection_class=(
            str(runtime_failure["rejection_class"])
            if runtime_failure is not None
            else "step_roundtrip_not_equivalent"
        ),
        retryable_with_recovery_profile=runtime_failure is not None,
        evidence=(
            runtime_failure["evidence"]
            if runtime_failure is not None
            else dict(roundtrip)
        ),
    )


def _edit_qualification_summary(qualification: Mapping[str, Any]) -> dict[str, Any]:
    selected = qualification.get("selected")
    if not isinstance(selected, Mapping):
        raise ValueError("runtime admission lacks a qualified edit binding")
    return {
        "schema_version": qualification.get("schema_version"),
        "status": qualification.get("status"),
        "source_key": qualification.get("source_key"),
        "selected": dict(selected),
        "attempt_count": len(qualification.get("attempts") or []),
        "candidate_count": qualification.get("candidate_count"),
        "candidate_limit": qualification.get("candidate_limit"),
        "selection_policy": qualification.get("selection_policy"),
        "nominal_solid_count": qualification.get("nominal_solid_count"),
    }


def _qualify_benchcad_binding(
    code: str,
    candidates: Sequence[Mapping[str, Any]],
    baseline_report: Mapping[str, Any],
    root: Path,
    *,
    timeout_seconds: int,
    memory_mb: int = 4096,
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    runtime_failure: dict[str, Any] | None = None
    for candidate_index, binding in enumerate(
        candidates[:EDIT_BINDING_QUALIFICATION_LIMIT]
    ):
        target, probes = _target_values(float(binding["base_value"]))
        probe_reports = []
        candidate_root = root / f"candidate_{candidate_index:02d}"
        for probe_index, value in enumerate(probes):
            code_path = candidate_root / f"probe_{probe_index:02d}.py"
            step_path = candidate_root / f"probe_{probe_index:02d}.step"
            report_path = candidate_root / f"probe_{probe_index:02d}.json"
            code_path.parent.mkdir(parents=True, exist_ok=True)
            code_path.write_text(
                _mutate_materialization_cadquery(code, binding, value),
                encoding="utf-8",
            )
            report = run_cadquery_source(
                code_path,
                step_path,
                report_path,
                timeout_seconds=timeout_seconds,
                memory_mb=memory_mb,
            )
            failure = _report_failure_contract(
                report,
                structural_class="cadquery_edit_probe_replay_failed",
            )
            roundtrip = (
                _step_roundtrip_qualification(
                    report,
                    step_path,
                    timeout_seconds=timeout_seconds,
                    memory_mb=memory_mb,
                )
                if report.get("status") == "success" and step_path.is_file()
                else {"status": "not_run", "qualified": False}
            )
            robust = _probe_is_robust_edit(baseline_report, report)
            probe_reports.append(
                {
                    "value": value,
                    "status": report.get("status"),
                    "solid_valid": report.get("solid_valid"),
                    "solid_count": report.get("solid_count"),
                    "geometry_changed": _report_geometry_changed(
                        baseline_report, report
                    ),
                    "failure_contract": failure,
                    "step_roundtrip": roundtrip,
                    "qualified": robust and roundtrip.get("qualified") is True,
                }
            )
            if failure is not None and failure["retryable_with_recovery_profile"]:
                runtime_failure = failure
            roundtrip_failure = _roundtrip_runtime_failure(roundtrip)
            if roundtrip_failure is not None:
                runtime_failure = roundtrip_failure
            if not probe_reports[-1]["qualified"]:
                break
        qualified = len(probe_reports) == 2 and all(
            record["qualified"] for record in probe_reports
        )
        attempt = {
            "binding": dict(binding),
            "target_value": target,
            "probe_values": probes,
            "probe_reports": probe_reports,
            "qualified": qualified,
        }
        attempts.append(attempt)
        if qualified:
            return {
                "schema_version": EDIT_BINDING_QUALIFICATION_SCHEMA_VERSION,
                "status": "qualified",
                "source_key": "benchcad",
                "selected": attempt,
                "attempts": attempts,
                "selection_policy": "first_robust_binding_in_frozen_preference_order",
                "candidate_limit": EDIT_BINDING_QUALIFICATION_LIMIT,
                "candidate_count": len(candidates),
                "nominal_solid_count": int(baseline_report.get("solid_count") or 0),
            }
        if runtime_failure is not None:
            break
    return {
        "schema_version": EDIT_BINDING_QUALIFICATION_SCHEMA_VERSION,
        "status": "unqualified",
        "source_key": "benchcad",
        "selected": None,
        "attempts": attempts,
        "selection_policy": "first_robust_binding_in_frozen_preference_order",
        "candidate_limit": EDIT_BINDING_QUALIFICATION_LIMIT,
        "candidate_count": len(candidates),
        "nominal_solid_count": int(baseline_report.get("solid_count") or 0),
        "rejection_reason": "no_robust_deterministic_edit_binding",
        "runtime_recovery_recommended": runtime_failure is not None,
        "runtime_failure": runtime_failure,
    }


def _set_json_pointer(payload: dict[str, Any], pointer: str, value: Any) -> None:
    tokens = [
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    ]
    current: Any = payload
    for token in tokens[:-1]:
        current = current[int(token)] if isinstance(current, list) else current[token]
    if isinstance(current, list):
        current[int(tokens[-1])] = value
    else:
        current[tokens[-1]] = value


def _get_json_pointer(payload: Mapping[str, Any], pointer: str) -> Any:
    current: Any = payload
    for token in (
        value.replace("~1", "/").replace("~0", "~") for value in pointer[1:].split("/")
    ):
        current = current[int(token)] if isinstance(current, list) else current[token]
    return current


def _qualify_fusion_binding(
    payload: Mapping[str, Any],
    bindings: Sequence[Mapping[str, Any]],
    baseline_report: Mapping[str, Any],
    root: Path,
    *,
    timeout_seconds: int,
    memory_mb: int = 4096,
) -> dict[str, Any]:
    support = analyze_history_support(payload)
    if support.get("edit_scoring_supported") is not True:
        raise AdmissionCandidateRejected(
            "Fusion item is outside the bounded source-parameter edit contract: "
            + ", ".join(support.get("edit_scoring_reasons") or ["unknown reason"]),
            rejection_class="unsupported_edit_scoring_contract",
        )
    nominal_solid_count = int(baseline_report.get("solid_count") or 0)
    if nominal_solid_count < 1:
        raise AdmissionCandidateRejected(
            "Fusion scoreable edit contract requires a nonempty nominal solid set",
            rejection_class="empty_nominal_solid_set",
        )
    attempts: list[dict[str, Any]] = []
    supplied_by_id = {
        str(value.get("binding_id")): value
        for value in bindings
        if isinstance(value, Mapping) and isinstance(value.get("binding_id"), str)
    }
    ranked = []
    for expected in support.get("scoreable_edit_bindings") or []:
        binding_id = str(expected.get("binding_id") or "")
        supplied = supplied_by_id.get(binding_id)
        if supplied is None:
            continue
        if dict(supplied) != dict(expected):
            raise RuntimeError(
                "Fusion edit binding drifted from the source-derived support contract: "
                f"{binding_id}"
            )
        ranked.append(supplied)
    if not ranked:
        raise RuntimeError(
            "Fusion reconstruction report omitted the source-supported edit binding"
        )
    runtime_failure: dict[str, Any] | None = None
    for candidate_index, binding in enumerate(
        ranked[:EDIT_BINDING_QUALIFICATION_LIMIT]
    ):
        scale_to_canonical = float(
            binding.get("scale_to_canonical") or SOURCE_LENGTH_TO_MM
        )
        base_mm = float(binding["base_value"]) * scale_to_canonical
        target_mm, probes_mm = _target_values(base_mm)
        probe_reports = []
        candidate_root = root / f"candidate_{candidate_index:02d}"
        for probe_index, value_mm in enumerate(probes_mm):
            edited = deepcopy(dict(payload))
            source_value = value_mm / scale_to_canonical
            _set_json_pointer(edited, str(binding["json_pointer"]), source_value)
            history_path = candidate_root / f"probe_{probe_index:02d}.json"
            step_path = candidate_root / f"probe_{probe_index:02d}.step"
            report_path = candidate_root / f"probe_{probe_index:02d}.report.json"
            write_json(history_path, edited)
            report = run_fusion360_occ_reconstruction(
                history_path,
                None,
                step_path,
                report_path,
                timeout_seconds=timeout_seconds,
                memory_mb=memory_mb,
            )
            failure = _report_failure_contract(
                report,
                structural_class="fusion_edit_probe_reconstruction_failed",
            )
            roundtrip = (
                _step_roundtrip_qualification(
                    report,
                    step_path,
                    timeout_seconds=timeout_seconds,
                    memory_mb=memory_mb,
                )
                if report.get("status") == "success" and step_path.is_file()
                else {"status": "not_run", "qualified": False}
            )
            role = str(binding.get("parameter_role"))
            if role not in {"extrude_distance", "sketch_circle_radius"}:
                raise ValueError(
                    "Fusion scoring qualification received an unsupported binding"
                )
            source_assignment_agrees = bool(
                math.isclose(
                    float(_get_json_pointer(edited, str(binding["json_pointer"]))),
                    source_value,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            )
            direct_brep_readback = bool(
                binding.get("direct_brep_parameter_readback") is True
            )
            if (
                direct_brep_readback
                and report.get("status") == "success"
                and step_path.is_file()
            ):
                measurement_runtime_failure = None
                try:
                    brep_measurement = measure_directional_extent_from_step(
                        step_path,
                        binding["extrusion_axis"],
                        timeout_seconds=timeout_seconds,
                        memory_mb=memory_mb,
                    )
                    measured_parameter_mm = float(
                        brep_measurement["extent_mm"]
                    ) / float(binding["extent_multiplier"])
                except (FusionReconstructionError, GeometryInspectionError) as exc:
                    brep_measurement = {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:1000],
                    }
                    if (
                        isinstance(exc, GeometryInspectionError)
                        and exc.retryable_with_recovery_profile
                    ):
                        measurement_runtime_failure = {
                            "rejection_class": (
                                "bounded_runtime_timeout"
                                if exc.failure_kind == "timeout"
                                else "bounded_runtime_memory_exhaustion"
                            ),
                            "retryable_with_recovery_profile": True,
                            "evidence": {
                                "stage": "fusion_edit_brep_measurement",
                                "failure_kind": exc.failure_kind,
                                "details": exc.evidence,
                                "error": str(exc)[:1000],
                            },
                        }
                    measured_parameter_mm = None
            else:
                brep_measurement = {
                    "status": "not_required",
                    "reason": (
                        "The qualified general edit contract uses exact source assignment, "
                        "nonzero B-Rep response, and a hidden target STEP instead of "
                        "claiming the edited parameter is directly readable from the B-Rep."
                    ),
                }
                measured_parameter_mm = None
                measurement_runtime_failure = None
            brep_measurement_agrees = (
                bool(
                    measured_parameter_mm is not None
                    and math.isclose(
                        measured_parameter_mm,
                        value_mm,
                        rel_tol=0.0,
                        abs_tol=1e-6,
                    )
                )
                if direct_brep_readback
                else None
            )
            geometry_realization_agrees = _probe_is_robust_edit(baseline_report, report)
            qualified = bool(
                geometry_realization_agrees
                and source_assignment_agrees
                and (brep_measurement_agrees is True if direct_brep_readback else True)
                and roundtrip.get("qualified") is True
            )
            probe_reports.append(
                {
                    "canonical_value_mm": value_mm,
                    "source_value_cm": source_value,
                    "status": report.get("status"),
                    "solid_valid": report.get("solid_valid"),
                    "solid_count": report.get("solid_count"),
                    "geometry_changed": _report_geometry_changed(
                        baseline_report, report
                    ),
                    "failure_contract": failure,
                    "source_assignment_agrees": source_assignment_agrees,
                    "brep_measurement_agrees": brep_measurement_agrees,
                    "geometry_realization_agrees": geometry_realization_agrees,
                    "parameter_evidence_mode": (
                        "direct_brep_parameter_readback"
                        if direct_brep_readback
                        else "source_assignment_plus_hidden_target_brep"
                    ),
                    "binding_measurement_method": (
                        "occt_brep_vertex_directional_extent_v1"
                        if direct_brep_readback
                        else "qualified_source_assignment_and_hidden_target_brep_v1"
                    ),
                    "binding_measured_values_mm": (
                        [measured_parameter_mm]
                        if measured_parameter_mm is not None
                        else []
                    ),
                    "brep_measurement": brep_measurement,
                    "step_roundtrip": roundtrip,
                    "qualified": qualified,
                }
            )
            if failure is not None and failure["retryable_with_recovery_profile"]:
                runtime_failure = failure
            roundtrip_failure = _roundtrip_runtime_failure(roundtrip)
            if roundtrip_failure is not None:
                runtime_failure = roundtrip_failure
            if measurement_runtime_failure is not None:
                runtime_failure = measurement_runtime_failure
            if not qualified:
                break
        qualified = len(probe_reports) == 2 and all(
            record["qualified"] for record in probe_reports
        )
        attempt = {
            "binding": dict(binding),
            "base_value_mm": base_mm,
            "target_value_mm": target_mm,
            "probe_values_mm": probes_mm,
            "probe_reports": probe_reports,
            "qualified": qualified,
        }
        attempts.append(attempt)
        if qualified:
            return {
                "schema_version": EDIT_BINDING_QUALIFICATION_SCHEMA_VERSION,
                "status": "qualified",
                "source_key": "fusion360",
                "selected": attempt,
                "attempts": attempts,
                "selection_policy": (
                    "first_robust_source_bound_profile_or_extrusion_binding_v1"
                ),
                "edit_replay_contract": EDIT_REPLAY_CONTRACT,
                "candidate_limit": EDIT_BINDING_QUALIFICATION_LIMIT,
                "candidate_count": len(ranked),
                "nominal_solid_count": int(baseline_report.get("solid_count") or 0),
            }
        if runtime_failure is not None:
            break
    if runtime_failure is not None:
        raise AdmissionCandidateRejected(
            "Fusion edit probe requires the recovery execution profile",
            rejection_class=str(runtime_failure["rejection_class"]),
            retryable_with_recovery_profile=True,
            evidence=runtime_failure["evidence"],
        )
    raise AdmissionCandidateRejected(
        "Fusion item has no robust qualified source-bound edit binding",
        rejection_class="no_robust_two_sided_edit_binding",
        evidence={
            "attempt_count": len(attempts),
            "candidate_count": len(ranked),
        },
    )


def _ranked_benchcad_bindings(code: str) -> list[dict[str, Any]]:
    collector = _NumericCallCollector()
    for node in walk_cadquery_ast(parse_cadquery_ast(code)):
        if isinstance(node, ast.Call):
            collector.consume(node)
    return sorted(
        collector.candidates,
        key=lambda value: (
            CALL_PREFERENCE.index(value["call"])
            if value["call"] in CALL_PREFERENCE
            else len(CALL_PREFERENCE),
            value["occurrence"],
            value["argument_index"],
        ),
    )


def _benchcad_edit_spec(
    code: str, qualification: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    ranked = _ranked_benchcad_bindings(code)
    if not ranked:
        raise ValueError("BenchCAD item has no deterministic numeric call binding")
    if qualification is not None:
        selected = qualification.get("selected")
        if qualification.get("status") != "qualified" or not isinstance(
            selected, Mapping
        ):
            raise ValueError("BenchCAD edit qualification is invalid")
        binding = dict(selected["binding"])
        target = float(selected["target_value"])
        probes = [float(value) for value in selected["probe_values"]]
    else:
        binding = ranked[0]
        target, probes = _target_values(binding["base_value"])
    label = f"{binding['call']}_arg_{binding['argument_index']}"
    measurement_name = f"cadquery_parameter_mm:{label}"
    qualified = qualification is not None
    nominal_solid_count = (
        int(qualification.get("nominal_solid_count") or 0)
        if qualification is not None
        else None
    )
    return {
        "adapter": "benchcad_cadquery_literal",
        "call": binding["call"],
        "occurrence": binding["occurrence"],
        "argument_index": binding["argument_index"],
        "source_pointer": binding["source_pointer"],
        "source_span": binding.get("source_span"),
        "parameter_label": label,
        "parameter_ids": [f"cadquery:{binding['source_pointer']}"],
        "feature_id": f"cadquery:{binding['call']}:{binding['occurrence']}",
        "base_value": binding["base_value"],
        "target_value": target,
        "probe_values": probes,
        "unit": "mm",
        "intent_description": "Deterministic source-bound, replay-qualified parameter edit.",
        "intent_origin": "deterministic_verified_replay_binding",
        "expected_geometry_effects": [
            "the replayed target STEP differs geometrically from the base STEP"
        ],
        "geometry_invariants": [
            "valid_solid_set",
            "preserve_nominal_solid_count",
        ],
        "nominal_solid_count": nominal_solid_count,
        "target_measurements": [measurement_name] if qualified else [],
        "target_measurement_binding": {
            "status": "bound" if qualified else "missing",
            "measurement_name": measurement_name if qualified else None,
            "reason": (
                "The exact CadQuery AST literal is bound to a successful two-sided "
                "replay probe and a hidden target STEP oracle."
                if qualified
                else "The syntactic CadQuery literal has not been replay-qualified."
            ),
        },
        "measurement_method": "bound_source_parameter_replay",
        "non_target_predicates": [
            "result remains a valid solid set",
            "result preserves the nominal solid count",
        ],
        "proxy_allowed_for_scoring": False,
        "scoring_truth_source": "verified_replay"
        if qualified
        else "candidate_only_until_replay",
        "task_scoring_ready": qualified,
        "qualified_edit_replay": qualified,
        "binding_qualification": dict(qualification)
        if qualification is not None
        else None,
        "task_style": "numeric_perturbation",
        "topology_change_policy": "solid count is preserved; topology partition changes are diagnostic",
    }


def _escape_pointer(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _numeric_parameter_leaves(value: Any, pointer: str = "") -> list[tuple[str, float]]:
    leaves: list[tuple[str, float]] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_pointer = pointer + "/" + _escape_pointer(str(key))
            leaves.extend(_numeric_parameter_leaves(child, child_pointer))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            leaves.extend(_numeric_parameter_leaves(child, pointer + f"/{index}"))
    elif (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) != 0
    ):
        leaves.append((pointer, float(value)))
    return leaves


def _json_edit_spec(payload: Mapping[str, Any], source_key: str) -> dict[str, Any]:
    if source_key != "futurecad":
        raise ValueError(f"unsupported generic JSON edit source: {source_key}")
    candidates: list[tuple[int, str, str, float, str]] = []
    for feature_id, feature in (payload.get("features") or {}).items():
        if not isinstance(feature, Mapping):
            continue
        operation = str(feature.get("type", "unknown")).lower()
        parameters = feature.get("parameters") or {}
        for pointer, value in _numeric_parameter_leaves(
            parameters,
            f"/features/{_escape_pointer(str(feature_id))}/parameters",
        ):
            priority = {
                "shell": 0,
                "chamfer": 1,
                "fillet": 2,
                "extrude": 3,
                "revolve": 4,
            }.get(operation, 10)
            candidates.append((priority, str(feature_id), pointer, value, operation))
    if not candidates:
        raise ValueError(
            f"{source_key} item has no deterministic numeric parameter binding"
        )
    _, feature_id, pointer, base, operation = min(
        candidates, key=lambda value: (value[0], value[2])
    )
    target, probes = _target_values(base)
    leaf_name = pointer.rsplit("/", 1)[-1]
    label = f"{operation}_{leaf_name}"
    return {
        "adapter": "futurecad_json_proxy",
        "json_pointers": [pointer],
        "parameter_label": label,
        "parameter_ids": [f"{source_key}:{feature_id}:{leaf_name}"],
        "feature_id": feature_id,
        "base_value": base,
        "target_value": target,
        "probe_values": probes,
        "unit": "mm",
        "intent_description": "Deterministic source-bound bootstrap parameter candidate.",
        "intent_origin": "deterministic_syntactic_candidate",
        "expected_geometry_effects": [
            "candidate effect requires a deterministic named geometry measurement"
        ],
        "geometry_invariants": ["single_valid_solid"],
        "target_measurements": [],
        "target_measurement_binding": {
            "status": "missing",
            "measurement_name": None,
            "reason": (
                "The source JSON pointer is bound, but no deterministic named "
                "geometry measurement is bound by bootstrap materialization."
            ),
        },
        "non_target_predicates": ["non-target source parameters remain unchanged"],
        "proxy_allowed_for_scoring": False,
        "scoring_truth_source": "candidate_only_until_replay",
        "task_scoring_ready": False,
        "task_style": "numeric_perturbation",
        "topology_change_policy": "must be determined by replay before publication",
    }


def _fusion_edit_spec(
    payload: Mapping[str, Any], qualification: Mapping[str, Any]
) -> dict[str, Any]:
    support = analyze_history_support(payload)
    bindings = support.get("scoreable_edit_bindings") or []
    if not support.get("edit_scoring_supported") or not bindings:
        raise ValueError(
            "Fusion item is outside the bounded source-parameter edit contract: "
            + ", ".join(
                support.get("edit_scoring_reasons")
                or ["no deterministic scoreable edit binding"]
            )
        )
    selected = qualification.get("selected")
    if qualification.get("status") != "qualified" or not isinstance(selected, Mapping):
        raise ValueError("Fusion edit qualification is invalid")
    binding = dict(selected["binding"])
    binding_ids = {
        str(value.get("binding_id")) for value in bindings if isinstance(value, Mapping)
    }
    if str(binding.get("binding_id")) not in binding_ids:
        raise ValueError("Fusion qualification selected a stale edit binding")
    base = float(selected["base_value_mm"])
    target = float(selected["target_value_mm"])
    probes = [float(value) for value in selected["probe_values_mm"]]
    parameter_role = str(binding["parameter_role"])
    if parameter_role not in {"extrude_distance", "sketch_circle_radius"}:
        raise ValueError("Fusion scoreable edit binding has an unsupported role")
    measurement_name = f"fusion_{parameter_role}_mm:{binding['binding_id']}"
    operation = str(binding.get("operation") or "")
    if not operation:
        consumers = [
            value
            for value in binding.get("consumer_features") or []
            if isinstance(value, Mapping)
        ]
        operation = str(consumers[-1].get("operation") or "") if consumers else ""
    expected_effect = {
        "extrude_distance": (
            "the bound extrusion, join, or cut extent produces a nonzero change "
            "in the replayed target B-Rep"
        ),
        "sketch_circle_radius": (
            "the consumed circular profile radius produces a nonzero change in "
            "the replayed target B-Rep"
        ),
    }[parameter_role]
    direct_brep_readback = bool(binding.get("direct_brep_parameter_readback") is True)
    measurement_method = (
        "occt_brep_vertex_directional_extent_v1"
        if direct_brep_readback
        else "qualified_source_assignment_and_hidden_target_brep_v1"
    )
    relations = [
        {
            "relation_id": f"{binding['binding_id']}:source_to_canonical",
            "expression": "canonical_value_mm == source_value_cm * 10",
            "relation_type": "exact_unit_conversion",
            "authority": "D0_deterministic",
        }
    ]
    if direct_brep_readback:
        relations.append(
            {
                "relation_id": f"{binding['binding_id']}:brep_extent",
                "expression": (
                    "directional_extent_mm == extrude_distance_mm * "
                    f"{float(binding['extent_multiplier']):g}"
                ),
                "relation_type": "verified_brep_measurement_identity",
                "authority": "D2_verified_replay",
            }
        )
    elif parameter_role == "sketch_circle_radius":
        relations.append(
            {
                "relation_id": f"{binding['binding_id']}:radius_to_diameter",
                "expression": "profile_diameter_mm == 2 * profile_radius_mm",
                "relation_type": "exact_geometric_parameter_identity",
                "authority": "D0_deterministic",
            }
        )
    result = {
        "adapter": "fusion360_qualified_source_bound_occ_edit_replay",
        "json_pointers": [binding["json_pointer"]],
        "parameter_label": parameter_role,
        "parameter_role": parameter_role,
        "parameter_ids": [binding["binding_id"]],
        "feature_id": binding["feature_id"],
        "target_feature_ids": [binding["feature_id"]],
        "base_value": base,
        "source_base_value": float(binding["base_value"]),
        "target_value": target,
        "probe_values": probes,
        "unit": "mm",
        "source_unit": "cm",
        "canonical_geometry_unit": "mm",
        "scale_to_canonical": float(binding["scale_to_canonical"]),
        "edit_family": str(binding.get("edit_family") or parameter_role),
        "source_operation": operation,
        "direct_brep_parameter_readback": direct_brep_readback,
        "intent_description": (
            "Change one source-explicit, replay-consumed Fusion history parameter "
            "under a bounded qualified replay contract while preserving all "
            "non-target history data."
        ),
        "intent_origin": "deterministic_verified_replay_binding",
        "expected_geometry_effects": [expected_effect],
        "geometry_invariants": [
            "valid_solid_set",
            "preserve_nominal_solid_count",
        ],
        "nominal_solid_count": int(qualification.get("nominal_solid_count") or 0),
        "target_measurements": [measurement_name],
        "target_measurement_binding": {
            "status": "bound",
            "measurement_name": measurement_name,
            "reason": (
                "The source JSON assignment is independently read back from the emitted "
                "STEP as a directional B-Rep extent along the frozen sketch normal."
                if direct_brep_readback
                else (
                    "The exact source assignment is replay-qualified by a nonzero valid "
                    "B-Rep response and a hidden target STEP. No direct B-Rep readback "
                    "of the source parameter is claimed."
                )
            ),
        },
        "measurement_method": measurement_method,
        "non_target_predicates": [
            "all non-target Fusion history parameters remain unchanged",
            "result preserves the nominal solid count",
        ],
        "proxy_allowed_for_scoring": False,
        "scoring_truth_source": "verified_replay",
        "task_scoring_ready": True,
        "qualified_edit_replay": True,
        "nominal_reconstruction_qualified": True,
        "binding_qualification": dict(qualification),
        "task_style": "numeric_perturbation",
        "deterministic_parameter_relations": relations,
        "topology_change_policy": "operation history is fixed; result topology may change only as a geometric consequence of the bound parameter",
        "reconstruction_contract": support["reconstruction_contract"],
        "edit_replay_contract": EDIT_REPLAY_CONTRACT,
    }
    if parameter_role == "extrude_distance":
        result.update(
            {
                "extrusion_axis": list(binding["extrusion_axis"]),
                "extent_multiplier": float(binding["extent_multiplier"]),
                "extent_type": binding["extent_type"],
            }
        )
    else:
        result.update(
            {
                "profile_id": str(binding["profile_id"]),
                "profile_role": str(binding["profile_role"]),
                "curve_type": str(binding["curve_type"]),
                "consumer_features": list(binding.get("consumer_features") or []),
            }
        )
    return result


def _verify_frozen_fusion_support(
    selected: Mapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    frozen = selected.get("fusion360_occ_reconstruction_support")
    observed = analyze_history_support(payload)
    if not isinstance(frozen, Mapping) or dict(frozen) != observed:
        raise ValueError(
            "Fusion selection support contract is stale; rerun census and freeze "
            f"before materialization: {selected.get('item_id')}"
        )
    if observed.get("interpretation_contract") != INTERPRETATION_CONTRACT:
        raise ValueError("Fusion runtime interpretation contract is inconsistent")
    return observed


def _copy_and_verify(source: Path, destination: Path, expected_sha256: str) -> None:
    if sha256_file(source) != expected_sha256:
        raise ValueError(f"source hash changed after selection: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _base_registry_record(
    selected: Mapping[str, Any], input_dir: Path, repo_root: Path
) -> dict[str, Any]:
    source = str(selected["source_key"])
    source_dataset = {
        "benchcad": "BenchCAD",
        "fusion360": "Fusion 360 Reconstruction",
    }[source]
    return {
        "item_id": selected["item_id"],
        "source_key": source,
        "source_dataset": source_dataset,
        "source_record_id": selected["source_record_id"],
        "input_dir": input_dir.relative_to(repo_root).as_posix(),
        "source_license": selected["license_status"],
        "redistribution_status": selected["license_status"],
        "source_snapshot": selected["source_snapshot"],
        "materialization_execution_profile": (
            {
                "profile_id": selected.get("admission_execution_profile"),
                "requirements": dict(
                    EXECUTION_PROFILE_BY_ID[
                        str(selected["admission_execution_profile"])
                    ]
                ),
            }
            if selected.get("admission_execution_profile") is not None
            else {
                "profile_id": None,
                "requirements": None,
                "reason": "preselection_qualification_attempt_controls_resources",
            }
        ),
        "selection_evidence": {
            "selection_rank": selected["selection_rank"],
            "split": selected["split"],
            "challenge_overlay": selected["challenge_overlay"],
            "complexity": selected["complexity"],
            "selection_stratum": selected["selection_stratum"],
            "exact_duplicate_key": selected["exact_duplicate_key"],
            "near_duplicate_key": selected["near_duplicate_key"],
            "selection_authority": selected["selection_authority"],
        },
        "source_notes": [
            "Selected before annotation using source-native and deterministic descriptors only.",
            "Model-authored annotations did not influence item admission or split assignment.",
        ],
        "source_units": "mm",
        "unit_scale_to_mm": 1,
        # Keep the registry's top-level interface identical across active
        # sources. Source-specific availability is represented explicitly in
        # synchronized_artifact_contract below.
        "source_preview": None,
        "reconstruction_step": None,
        "reconstruction_report": None,
        "fusion360_reconstruction_evidence": {
            "availability": "not_applicable",
            "reason": "source_does_not_use_independent_occ_reconstruction",
        },
    }


def _artifact_contract_entry(
    *,
    availability: str,
    path: str | None,
    sha256: str | None,
    authority: str | None,
    reason: str | None,
) -> dict[str, Any]:
    return {
        "availability": availability,
        "path": path,
        "sha256": sha256,
        "authority": authority,
        "reason": reason,
    }


def _synchronized_artifact_contract(
    registry: Mapping[str, Any], source_key: str
) -> dict[str, Any]:
    hashes = registry["artifact_hashes"]

    def available(role: str, path: str, authority: str) -> dict[str, Any]:
        return _artifact_contract_entry(
            availability="available",
            path=path,
            sha256=str(hashes[role]),
            authority=authority,
            reason=None,
        )

    def unavailable(status: str, reason: str) -> dict[str, Any]:
        return _artifact_contract_entry(
            availability=status,
            path=None,
            sha256=None,
            authority=None,
            reason=reason,
        )

    roles = {
        "canonical_step": available(
            "canonical_step",
            str(registry["canonical_step"]),
            "S0_source_explicit" if source_key == "fusion360" else "D2_verified_replay",
        ),
        "native_parametric_history": available(
            "native_history",
            str(registry["native_history"]),
            "S0_source_explicit",
        ),
        "source_preview": (
            available(
                "source_preview",
                str(registry["source_preview"]),
                "S0_source_explicit",
            )
            if isinstance(registry.get("source_preview"), str)
            and "source_preview" in hashes
            else unavailable("source_absent", "source_record_has_no_frozen_preview")
        ),
        "source_metadata": (
            available("source_row", "source_row.json", "S0_source_explicit")
            if "source_row" in hashes
            else unavailable(
                "not_applicable",
                "native_history_already_contains_the_source_record",
            )
        ),
        "cadquery_source": (
            available(
                "native_history",
                str(registry["native_history"]),
                "S0_source_explicit",
            )
            if source_key == "benchcad"
            else unavailable(
                "not_applicable",
                "fusion_history_is_reconstructed_directly_without_cadquery_translation",
            )
        ),
        "occ_reconstruction_step": (
            available(
                "occ_reconstruction_step",
                str(registry["reconstruction_step"]),
                "D1_deterministic_geometry",
            )
            if source_key == "fusion360"
            else unavailable(
                "not_applicable",
                "benchcad_executes_its_source_cadquery_program",
            )
        ),
        "occ_reconstruction_report": (
            available(
                "occ_reconstruction_report",
                str(registry["reconstruction_report"]),
                "D1_deterministic_geometry",
            )
            if source_key == "fusion360"
            else unavailable(
                "not_applicable",
                "benchcad_executes_its_source_cadquery_program",
            )
        ),
        "edit_binding_qualification": (
            available(
                "edit_binding_qualification",
                "edit_binding_qualification.json",
                "D2_verified_replay",
            )
            if "edit_binding_qualification" in hashes
            else unavailable(
                "not_applicable",
                "source_is_outside_the_two_source_qualified_edit_contract",
            )
        ),
        "admission_qualification": available(
            "admission_qualification",
            "admission_qualification.json",
            "D2_verified_runtime_admission",
        ),
    }
    if tuple(roles) != SYNCHRONIZED_ARTIFACT_ROLES:
        raise AssertionError("synchronized artifact role order drifted")
    return {
        "schema_version": SYNCHRONIZED_ARTIFACT_CONTRACT_VERSION,
        "roles": roles,
    }


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _read_materialization_record(path: Path, item_id: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _MaterializationRecordInvalid(
            f"materialization record is unreadable for {item_id}: {path}"
        ) from exc
    if not isinstance(value, dict):
        raise _MaterializationRecordInvalid(
            f"materialization record root is not an object for {item_id}: {path}"
        )
    return value


def _native_artifact_path(native: Path, raw: Any, *, field: str, item_id: str) -> Path:
    if not isinstance(raw, str) or not raw or Path(raw).is_absolute():
        raise _MaterializationRecordInvalid(
            f"materialization record has an invalid {field} path for {item_id}"
        )
    path = (native / raw).resolve()
    try:
        path.relative_to(native.resolve())
    except ValueError as exc:
        raise _MaterializationRecordInvalid(
            f"materialization {field} path escapes the native root for {item_id}"
        ) from exc
    return path


def _validate_materialization_record_value(
    record: Mapping[str, Any],
    selected: Mapping[str, Any],
    *,
    repo_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    item_id = str(selected["item_id"])
    if record.get("selection_candidate_sha256") != sha256_json(dict(selected)):
        raise _MaterializationSelectionMismatch(
            f"materialization record does not match the full frozen candidate: {item_id}"
        )
    if record.get("selection_source_sha256") != selected.get("source_sha256"):
        raise _MaterializationSelectionMismatch(
            f"materialization record does not match selection: {item_id}"
        )
    for field in ("item_id", "source_key", "source_record_id"):
        if field in selected and record.get(field) != selected.get(field):
            raise _MaterializationSelectionMismatch(
                f"materialization record {field} does not match selection: {item_id}"
            )

    missing = sorted(MATERIALIZATION_RECORD_REQUIRED_FIELDS - set(record))
    if missing:
        raise _MaterializationRecordInvalid(
            f"materialization record schema is missing fields for {item_id}: {missing}"
        )
    if record.get("materialization_schema_version") != (
        MATERIALIZED_SOURCE_SCHEMA_VERSION
    ):
        raise _MaterializationRecordInvalid(
            f"materialization record schema version is invalid for {item_id}"
        )
    if record.get("materialization_status") != "ready":
        raise _MaterializationRecordInvalid(
            f"materialization record is not ready for {item_id}"
        )
    source_key = record.get("source_key")
    if source_key not in SOURCE_REQUIRED_ARTIFACT_ROLES:
        raise _MaterializationRecordInvalid(
            f"materialization record source is invalid for {item_id}: {source_key}"
        )
    for field in ("canonical_step", "native_history"):
        if not isinstance(record.get(field), str) or not record.get(field):
            raise _MaterializationRecordInvalid(
                f"materialization record field {field} is invalid for {item_id}"
            )
    if not isinstance(record.get("edit_spec"), Mapping):
        raise _MaterializationRecordInvalid(
            f"materialization edit spec is invalid for {item_id}"
        )

    readiness = record.get("materialization_readiness")
    if (
        not isinstance(readiness, Mapping)
        or readiness.get("readiness_version") != MATERIALIZATION_READINESS_VERSION
        or readiness.get("construction_ready") is not True
        or readiness.get("task_scoring_ready") is not True
        or readiness.get("blocking_reasons") != []
        or not isinstance(readiness.get("blocking_reasons"), list)
    ):
        raise _MaterializationRecordInvalid(
            f"materialization readiness schema is invalid for {item_id}"
        )

    input_dir = record.get("input_dir")
    if not isinstance(input_dir, str) or not input_dir or Path(input_dir).is_absolute():
        raise _MaterializationRecordInvalid(
            f"materialization input_dir is invalid for {item_id}"
        )
    native = (repo_root / input_dir).resolve()
    expected_native = (output_root / "source_items" / item_id / "native").resolve()
    try:
        native.relative_to(repo_root.resolve())
        expected_native.relative_to(repo_root.resolve())
    except ValueError as exc:
        raise _MaterializationRecordInvalid(
            f"materialization native root escapes the repository for {item_id}"
        ) from exc
    if native != expected_native or not native.is_dir():
        raise _MaterializationRecordInvalid(
            f"materialization native root is missing or inconsistent for {item_id}"
        )

    artifact_paths: dict[str, Path | None] = {
        "canonical_step": _native_artifact_path(
            native, record["canonical_step"], field="canonical_step", item_id=item_id
        ),
        "native_history": _native_artifact_path(
            native, record["native_history"], field="native_history", item_id=item_id
        ),
        "source_row": (native / "source_row.json").resolve(),
        "generated_replay_code": (
            native / "generated_from_futurecad_json.cadquery.py"
        ).resolve(),
        "occ_reconstruction_step": (
            native / OCC_RECONSTRUCTION_STEP_FILENAME
        ).resolve(),
        "occ_reconstruction_report": (
            native / OCC_RECONSTRUCTION_REPORT_FILENAME
        ).resolve(),
        "source_preview": (
            _native_artifact_path(
                native,
                record.get("source_preview"),
                field="source_preview",
                item_id=item_id,
            )
            if isinstance(record.get("source_preview"), str)
            else None
        ),
        "edit_binding_qualification": (
            native / "edit_binding_qualification.json"
        ).resolve(),
        "admission_qualification": (native / "admission_qualification.json").resolve(),
    }
    artifact_hashes = record.get("artifact_hashes")
    if not isinstance(artifact_hashes, Mapping):
        raise _MaterializationRecordInvalid(
            f"materialization artifact hash schema is invalid for {item_id}"
        )
    unknown_roles = sorted(set(artifact_hashes) - MATERIALIZATION_ARTIFACT_ROLES)
    if unknown_roles:
        raise _MaterializationRecordInvalid(
            f"materialization artifact hash roles are invalid for {item_id}: {unknown_roles}"
        )
    missing_roles = sorted(
        SOURCE_REQUIRED_ARTIFACT_ROLES[str(source_key)] - set(artifact_hashes)
    )
    if missing_roles:
        raise _MaterializationRecordInvalid(
            f"materialization artifact hashes are incomplete for {item_id}: {missing_roles}"
        )
    if source_key == "fusion360":
        source_artifact_hashes = selected.get("source_artifact_hashes")
        if not isinstance(source_artifact_hashes, Mapping):
            raise _MaterializationRecordInvalid(
                f"Fusion frozen artifact hashes are missing for {item_id}"
            )
        frozen_bindings = {
            "native_history": selected.get("source_sha256"),
            "canonical_step": source_artifact_hashes.get("canonical_step"),
            "source_preview": source_artifact_hashes.get("preview"),
        }
        for role, frozen_hash in frozen_bindings.items():
            if not _is_sha256(frozen_hash):
                raise _MaterializationRecordInvalid(
                    f"Fusion frozen artifact hash is invalid for {item_id}: {role}"
                )
            if artifact_hashes.get(role) != frozen_hash:
                raise _MaterializationRecordInvalid(
                    f"Fusion artifact does not match the frozen selection for "
                    f"{item_id}: {role}"
                )
    for role, expected_hash in artifact_hashes.items():
        if not _is_sha256(expected_hash):
            raise _MaterializationRecordInvalid(
                f"materialization artifact hash is invalid for {item_id}: {role}"
            )
        artifact = artifact_paths[str(role)]
        if artifact is None or not artifact.is_file():
            raise _MaterializationRecordInvalid(
                f"materialization artifact is missing for {item_id}: {role}"
            )
        if pipeline_sha256_file(artifact) != expected_hash:
            raise _MaterializationRecordInvalid(
                f"materialization artifact changed for {item_id}: {role}"
            )

    contract = record.get("synchronized_artifact_contract")
    if (
        not isinstance(contract, Mapping)
        or contract.get("schema_version") != SYNCHRONIZED_ARTIFACT_CONTRACT_VERSION
        or not isinstance(contract.get("roles"), Mapping)
        or set(contract["roles"]) != set(SYNCHRONIZED_ARTIFACT_ROLES)
    ):
        raise _MaterializationRecordInvalid(
            f"materialization artifact contract schema is invalid for {item_id}"
        )
    contract_paths = {
        "canonical_step": record["canonical_step"],
        "native_parametric_history": record["native_history"],
        "source_preview": record.get("source_preview"),
        "source_metadata": "source_row.json",
        "cadquery_source": record["native_history"],
        "occ_reconstruction_step": record.get("reconstruction_step"),
        "occ_reconstruction_report": record.get("reconstruction_report"),
        "edit_binding_qualification": record.get("edit_binding_qualification"),
        "admission_qualification": record.get("admission_qualification"),
    }
    for role, raw_entry in contract["roles"].items():
        if not isinstance(raw_entry, Mapping):
            raise _MaterializationRecordInvalid(
                f"materialization artifact contract role is invalid for {item_id}: {role}"
            )
        availability = raw_entry.get("availability")
        if availability == AVAILABLE_ARTIFACT_STATUS:
            artifact_role = CONTRACT_ROLE_TO_ARTIFACT_ROLE[str(role)]
            if (
                raw_entry.get("path") != contract_paths[str(role)]
                or raw_entry.get("sha256") != artifact_hashes.get(artifact_role)
                or not isinstance(raw_entry.get("authority"), str)
                or not raw_entry.get("authority")
                or raw_entry.get("reason") is not None
            ):
                raise _MaterializationRecordInvalid(
                    f"materialization available artifact contract is invalid for {item_id}: {role}"
                )
        elif availability in UNAVAILABLE_ARTIFACT_STATUSES:
            if (
                raw_entry.get("path") is not None
                or raw_entry.get("sha256") is not None
                or raw_entry.get("authority") is not None
                or not isinstance(raw_entry.get("reason"), str)
                or not raw_entry.get("reason")
            ):
                raise _MaterializationRecordInvalid(
                    f"materialization unavailable artifact contract is invalid for {item_id}: {role}"
                )
        else:
            raise _MaterializationRecordInvalid(
                f"materialization artifact availability is invalid for {item_id}: {role}"
            )
    return dict(record)


def _remove_materialization_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _resume_materialization(
    selected: Mapping[str, Any],
    *,
    repo_root: Path,
    output_root: Path,
    final_root: Path,
    record_path: Path,
) -> Path | None:
    if not (
        final_root.exists()
        or final_root.is_symlink()
        or record_path.exists()
        or record_path.is_symlink()
    ):
        return None
    item_id = str(selected["item_id"])
    internal_path = final_root / "registry_record.json"
    paths = {"internal": internal_path, "external": record_path}
    valid: dict[str, dict[str, Any]] = {}
    mismatches: list[_MaterializationSelectionMismatch] = []
    for label, path in paths.items():
        if not path.is_file():
            continue
        try:
            value = _read_materialization_record(path, item_id)
            valid[label] = _validate_materialization_record_value(
                value,
                selected,
                repo_root=repo_root,
                output_root=output_root,
            )
        except _MaterializationSelectionMismatch as exc:
            mismatches.append(exc)
        except _MaterializationRecordInvalid:
            continue

    if set(valid) == {"internal", "external"} and (
        valid["internal"] == valid["external"]
    ):
        return record_path
    if len(valid) == 1:
        authoritative_label, authoritative = next(iter(valid.items()))
        repair_label = "external" if authoritative_label == "internal" else "internal"
        _remove_materialization_path(paths[repair_label])
        write_json(paths[repair_label], authoritative)
        _validated_materialization_record(
            selected,
            repo_root=repo_root,
            output_root=output_root,
        )
        return record_path
    if not valid and mismatches:
        raise mismatches[0]

    _remove_materialization_path(record_path)
    _remove_materialization_path(final_root)
    return None


def materialize_selected_item(
    *,
    selected: Mapping[str, Any],
    repo_root: Path,
    output_root: Path,
    benchcad_root: Path,
    futurecad_root: Path | None,
    fusion360_root: Path,
    timeout_seconds: int = 180,
    cadquery_memory_mb: int = 4096,
    write_source_renders: bool = True,
) -> Path:
    admission_profile_id = selected.get("admission_execution_profile")
    if admission_profile_id is not None:
        profile = EXECUTION_PROFILE_BY_ID.get(str(admission_profile_id))
        if profile is None:
            raise ValueError(
                f"unknown frozen admission execution profile: {admission_profile_id}"
            )
        timeout_seconds = max(timeout_seconds, int(profile["timeout_seconds"]))
        cadquery_memory_mb = max(
            cadquery_memory_mb,
            int(profile["cadquery_memory_mb"]),
        )
    item_id = str(selected["item_id"])
    final_root = output_root / "source_items" / item_id
    record_path = output_root / "materialization_records" / f"{item_id}.json"
    resumed = _resume_materialization(
        selected,
        repo_root=repo_root,
        output_root=output_root,
        final_root=final_root,
        record_path=record_path,
    )
    if resumed is not None:
        return resumed
    temporary_root = output_root / ".materializing" / f"{item_id}.{os.getpid()}"
    if temporary_root.exists():
        shutil.rmtree(temporary_root)
    native = temporary_root / "native"
    native.mkdir(parents=True)
    source_key = str(selected["source_key"])
    registry = _base_registry_record(selected, final_root / "native", repo_root)
    admission_qualification: dict[str, Any]
    if source_key == "benchcad":
        row = _load_benchcad_row(benchcad_root, selected["source_locator"])
        _verify_benchcad_source(
            benchcad_root,
            selected["source_locator"],
            row,
            str(selected["source_sha256"]),
        )
        code_path = native / "cadquery.py"
        code_path.write_text(str(row["code"]).rstrip() + "\n", encoding="utf-8")
        source_row = {
            key: value for key, value in row.items() if key not in IMAGE_FIELDS
        }
        write_json(native / "source_row.json", source_row)
        if write_source_renders:
            for field in IMAGE_FIELDS:
                _write_image(row.get(field), native / f"{field}.png", benchcad_root)
        step_path = native / "generated_from_cadquery.step"
        report_path = native / "cadquery_replay_report.json"
        report = run_cadquery_source(
            code_path,
            step_path,
            report_path,
            timeout_seconds=timeout_seconds,
            memory_mb=cadquery_memory_mb,
        )
        _raise_failed_report(
            report,
            context=f"BenchCAD replay failed for {item_id}",
            structural_class="cadquery_nominal_replay_failed",
        )
        if (
            not report.get("solid_valid")
            or int(report.get("solid_count") or 0) < 1
            or float(report.get("volume") or 0.0) <= 0.0
        ):
            raise AdmissionCandidateRejected(
                f"BenchCAD replay produced an invalid solid set for {item_id}",
                rejection_class="invalid_solid_set",
                evidence=_geometry_report_summary(report),
            )
        roundtrip = _step_roundtrip_qualification(
            report,
            step_path,
            timeout_seconds=timeout_seconds,
            memory_mb=cadquery_memory_mb,
        )
        write_json(native / "cadquery_step_roundtrip_report.json", roundtrip)
        if roundtrip.get("qualified") is not True:
            _raise_unqualified_roundtrip(
                roundtrip,
                context=f"BenchCAD STEP round-trip failed for {item_id}",
            )
        qualification = _qualify_benchcad_binding(
            str(row["code"]),
            _ranked_benchcad_bindings(str(row["code"])),
            report,
            native / "edit_binding_qualification_artifacts",
            timeout_seconds=timeout_seconds,
            memory_mb=cadquery_memory_mb,
        )
        write_json(native / "edit_binding_qualification.json", qualification)
        if qualification.get("status") != "qualified":
            runtime_failure = qualification.get("runtime_failure")
            raise AdmissionCandidateRejected(
                "BenchCAD item has no robust deterministic edit binding: "
                f"attempted={len(qualification.get('attempts') or [])}, "
                f"candidates={qualification.get('candidate_count')}",
                rejection_class=(
                    str(runtime_failure["rejection_class"])
                    if isinstance(runtime_failure, Mapping)
                    else "no_robust_two_sided_edit_binding"
                ),
                retryable_with_recovery_profile=bool(
                    qualification.get("runtime_recovery_recommended")
                ),
                evidence=(
                    runtime_failure.get("evidence")
                    if isinstance(runtime_failure, Mapping)
                    else {
                        "attempt_count": len(qualification.get("attempts") or []),
                        "candidate_count": qualification.get("candidate_count"),
                    }
                ),
            )
        admission_qualification = {
            "schema_version": ADMISSION_QUALIFICATION_SCHEMA_VERSION,
            "source_key": "benchcad",
            "source_sha256": selected["source_sha256"],
            "status": "qualified",
            "nominal_geometry": _geometry_report_summary(report),
            "step_roundtrip": roundtrip,
            "edit_binding": _edit_qualification_summary(qualification),
            "contracts": {
                "cadquery_execution": (
                    "isolated_source_replay_with_bounded_resources_v1"
                ),
                "step_roundtrip": "valid_solid_count_volume_bbox_v1",
                "edit_binding": "two_sided_geometry_changing_replay_v1",
            },
        }
        registry.update(
            {
                "canonical_step": step_path.name,
                "native_history": code_path.name,
                "oracle_authority": "native_cadquery",
                "edit_spec": _benchcad_edit_spec(str(row["code"]), qualification),
                "edit_binding_qualification": "edit_binding_qualification.json",
            }
        )
    elif source_key == "futurecad":
        from cadengbench.futurecad_to_cadquery import (
            generate_futurecad_cadquery_source,
        )

        if futurecad_root is None:
            raise ValueError("FutureCAD materialization requires --futurecad-root")
        source = futurecad_root / str(selected["source_locator"]["path"])
        native_history = native / source.name
        _copy_and_verify(source, native_history, str(selected["source_sha256"]))
        payload = json.loads(native_history.read_text(encoding="utf-8"))
        conversion = generate_futurecad_cadquery_source(
            payload, str(selected["source_record_id"])
        )
        if not conversion.complete or conversion.unsupported_operations:
            raise RuntimeError(
                f"FutureCAD conversion is incomplete for frozen item {item_id}: "
                f"{conversion.unsupported_operations}"
            )
        code_path = native / "generated_from_futurecad_json.cadquery.py"
        code_path.write_text(conversion.source, encoding="utf-8")
        step_path = native / "generated_from_futurecad_json.step"
        report_path = native / "futurecad_replay_report.json"
        report = run_cadquery_source(
            code_path, step_path, report_path, timeout_seconds=timeout_seconds
        )
        if report.get("status") != "success" or not report.get("solid_valid"):
            raise RuntimeError(f"FutureCAD proxy replay failed for {item_id}: {report}")
        admission_qualification = {
            "schema_version": ADMISSION_QUALIFICATION_SCHEMA_VERSION,
            "source_key": "futurecad",
            "source_sha256": selected["source_sha256"],
            "status": "legacy_not_evaluation_ready",
            "nominal_geometry": _geometry_report_summary(report),
            "contracts": {
                "status": "inactive_source_compatibility_only",
            },
        }
        registry.update(
            {
                "canonical_step": step_path.name,
                "native_history": native_history.name,
                "oracle_authority": "native_futurecad_json_with_generated_proxy_geometry",
                "edit_spec": _json_edit_spec(payload, source_key),
            }
        )
    elif source_key == "fusion360":
        locator = selected["source_locator"]
        history_source = fusion360_root / str(locator["history_path"])
        history = native / history_source.name
        _copy_and_verify(history_source, history, str(selected["source_sha256"]))
        source_artifact_hashes = selected.get("source_artifact_hashes") or {}
        expected_step_hash = source_artifact_hashes.get("canonical_step")
        if not isinstance(expected_step_hash, str):
            raise ValueError(f"Fusion selection lacks a frozen STEP hash: {item_id}")
        step_source = fusion360_root / str(locator["step_path"])
        step = native / step_source.name
        _copy_and_verify(step_source, step, expected_step_hash)
        preview_path = locator.get("preview_path")
        expected_preview_hash = source_artifact_hashes.get("preview")
        if not isinstance(preview_path, str) or not preview_path:
            raise ValueError(f"Fusion selection lacks a frozen preview path: {item_id}")
        if not isinstance(expected_preview_hash, str):
            raise ValueError(f"Fusion selection lacks a frozen preview hash: {item_id}")
        preview = fusion360_root / preview_path
        if not preview.is_file():
            raise ValueError(f"Fusion frozen preview is missing: {item_id}: {preview}")
        copied_preview = native / preview.name
        _copy_and_verify(preview, copied_preview, expected_preview_hash)
        payload = json.loads(history.read_text(encoding="utf-8"))
        frozen_support = _verify_frozen_fusion_support(selected, payload)
        reconstruction_step = native / OCC_RECONSTRUCTION_STEP_FILENAME
        reconstruction_report_path = native / OCC_RECONSTRUCTION_REPORT_FILENAME
        reconstruction_report = run_fusion360_occ_reconstruction(
            history,
            step,
            reconstruction_step,
            reconstruction_report_path,
            timeout_seconds=timeout_seconds,
            memory_mb=cadquery_memory_mb,
        )
        _raise_failed_report(
            reconstruction_report,
            context=f"Fusion independent OCC reconstruction failed for {item_id}",
            structural_class="fusion_nominal_reconstruction_failed",
        )
        if reconstruction_report.get("schema_version") != RECONSTRUCTION_REPORT_VERSION:
            raise RuntimeError("Fusion reconstruction report schema drifted")
        if reconstruction_report.get("support") != frozen_support:
            raise RuntimeError(
                "Fusion reconstruction report support bindings drifted from source history"
            )
        fidelity = reconstruction_report.get("fidelity")
        if not isinstance(fidelity, Mapping):
            raise RuntimeError("Fusion reconstruction report lacks fidelity evidence")
        reconstruction_state = fidelity.get("qualification_status")
        if (
            reconstruction_state != NOMINAL_EQUIVALENT_STATE
            or reconstruction_report.get("solid_valid") is not True
            or int(reconstruction_report.get("solid_count") or 0) < 1
            or float(reconstruction_report.get("volume") or 0.0) <= 0.0
        ):
            raise AdmissionCandidateRejected(
                f"Fusion independent OCC reconstruction gate failed for {item_id}: "
                f"qualification={reconstruction_state}",
                rejection_class="fusion_nominal_reconstruction_not_equivalent",
                evidence={
                    "qualification_status": reconstruction_state,
                    "geometry": _geometry_report_summary(reconstruction_report),
                },
            )
        report_bindings = frozen_support.get("editable_bindings")
        if not isinstance(report_bindings, list):
            raise RuntimeError("Fusion source support lacks an editable binding list")
        edit_qualification = _qualify_fusion_binding(
            payload,
            report_bindings,
            reconstruction_report,
            native / "edit_binding_qualification_artifacts",
            timeout_seconds=timeout_seconds,
            memory_mb=cadquery_memory_mb,
        )
        write_json(native / "edit_binding_qualification.json", edit_qualification)
        try:
            canonical_geometry = {
                "status": "success",
                **shape_stats(
                    step,
                    timeout_seconds=timeout_seconds,
                    memory_mb=cadquery_memory_mb,
                ),
            }
        except GeometryInspectionError as exc:
            raise AdmissionCandidateRejected(
                f"Fusion source STEP is not a valid solid set: {item_id}: {exc}",
                rejection_class="invalid_solid_set",
            ) from exc
        if (
            canonical_geometry.get("solid_valid") is not True
            or int(canonical_geometry.get("solid_count") or 0) < 1
            or float(canonical_geometry.get("volume") or 0.0) <= 0.0
        ):
            raise AdmissionCandidateRejected(
                f"Fusion source STEP is not a valid solid set: {item_id}",
                rejection_class="invalid_solid_set",
            )
        source_step_roundtrip = _step_roundtrip_qualification(
            canonical_geometry,
            step,
            timeout_seconds=timeout_seconds,
            memory_mb=cadquery_memory_mb,
        )
        if source_step_roundtrip.get("qualified") is not True:
            _raise_unqualified_roundtrip(
                source_step_roundtrip,
                context=f"Fusion source STEP round-trip failed for {item_id}",
            )
        admission_qualification = {
            "schema_version": ADMISSION_QUALIFICATION_SCHEMA_VERSION,
            "source_key": "fusion360",
            "source_sha256": selected["source_sha256"],
            "source_step_sha256": expected_step_hash,
            "status": "qualified",
            "nominal_geometry": _geometry_report_summary(canonical_geometry),
            "step_roundtrip": source_step_roundtrip,
            "reconstruction_qualification": {
                "state": reconstruction_state,
                "contract": RECONSTRUCTION_CONTRACT,
                "interpretation_contract": INTERPRETATION_CONTRACT,
                "report_schema_version": RECONSTRUCTION_REPORT_VERSION,
                "operation_trace": reconstruction_report.get("operation_trace"),
            },
            "edit_binding": _edit_qualification_summary(edit_qualification),
            "contracts": {
                "nominal_authority": "frozen_source_step",
                "reconstruction": RECONSTRUCTION_CONTRACT,
                "edit_replay": EDIT_REPLAY_CONTRACT,
            },
        }
        registry.update(
            {
                "canonical_step": step.name,
                "native_history": history.name,
                "source_preview": copied_preview.name,
                "reconstruction_step": reconstruction_step.name,
                "reconstruction_report": reconstruction_report_path.name,
                "oracle_authority": "fusion_source_history_and_source_step",
                "edit_spec": _fusion_edit_spec(payload, edit_qualification),
                "edit_binding_qualification": "edit_binding_qualification.json",
                "fusion360_reconstruction_evidence": {
                    "contract": RECONSTRUCTION_CONTRACT,
                    "interpretation_contract": INTERPRETATION_CONTRACT,
                    "report_schema_version": RECONSTRUCTION_REPORT_VERSION,
                    "evidence_state": reconstruction_state,
                    "source_step_is_nominal_geometry_authority": True,
                    "reconstruction_is_scoring_authority": False,
                    "qualified_edit_replay_is_scoring_authority": True,
                    "qualified_edit_replay_scope": "bounded_frozen_parameter_edit_only",
                    "native_fusion_execution_used": False,
                    "topology_partition_comparison": reconstruction_report["fidelity"][
                        "topology_partition_comparison"
                    ],
                },
            }
        )
        registry["source_units"] = "cm"
        registry["unit_scale_to_mm"] = SOURCE_LENGTH_TO_MM
        registry["source_notes"].extend(
            [
                "The supplied source STEP remains nominal geometry authority.",
                "The generated STEP is an independent OCC reconstruction proxy, not Autodesk Fusion execution.",
                "Nominal solid-set equivalence does not assert identical topology partitioning or persistent face identity.",
            ]
        )
    else:
        raise ValueError(f"unsupported materialization source: {source_key}")
    expected_admission = selected.get("admission_qualification")
    if isinstance(expected_admission, Mapping):
        admission_differences = _admission_qualification_differences(
            expected_admission,
            admission_qualification,
        )
        if admission_differences:
            raise RuntimeError(
                f"runtime admission qualification drifted for {item_id}: "
                + "; ".join(admission_differences)
            )
    write_json(native / "admission_qualification.json", admission_qualification)
    registry["admission_qualification"] = "admission_qualification.json"
    registry["manufacturing_scenario_id"] = (
        f"{item_id}:manufacturing-context:unassigned:v1"
    )
    measurement_binding = registry["edit_spec"].get("target_measurement_binding") or {}
    task_scoring_ready = bool(registry["edit_spec"].get("task_scoring_ready"))
    registry["materialization_readiness"] = {
        "readiness_version": MATERIALIZATION_READINESS_VERSION,
        "construction_ready": True,
        "task_scoring_ready": task_scoring_ready,
        "blocking_reasons": []
        if task_scoring_ready
        else (
            ["deterministic_named_target_measurement_binding_missing"]
            if measurement_binding.get("status") != "bound"
            else ["deterministic_target_measurement_not_yet_verified"]
        ),
    }
    registry["artifact_hashes"] = {
        "canonical_step": pipeline_sha256_file(native / registry["canonical_step"]),
        "native_history": pipeline_sha256_file(native / registry["native_history"]),
    }
    source_row = native / "source_row.json"
    generated_code = native / "generated_from_futurecad_json.cadquery.py"
    fusion_reconstruction_step = native / OCC_RECONSTRUCTION_STEP_FILENAME
    fusion_reconstruction_report = native / OCC_RECONSTRUCTION_REPORT_FILENAME
    edit_binding_qualification = native / "edit_binding_qualification.json"
    admission_qualification_path = native / "admission_qualification.json"
    source_preview = (
        native / str(registry["source_preview"])
        if isinstance(registry.get("source_preview"), str)
        else None
    )
    if source_row.is_file():
        registry["artifact_hashes"]["source_row"] = pipeline_sha256_file(source_row)
    if generated_code.is_file():
        registry["artifact_hashes"]["generated_replay_code"] = pipeline_sha256_file(
            generated_code
        )
    if fusion_reconstruction_step.is_file():
        registry["artifact_hashes"]["occ_reconstruction_step"] = pipeline_sha256_file(
            fusion_reconstruction_step
        )
    if fusion_reconstruction_report.is_file():
        registry["artifact_hashes"]["occ_reconstruction_report"] = pipeline_sha256_file(
            fusion_reconstruction_report
        )
    if edit_binding_qualification.is_file():
        registry["artifact_hashes"]["edit_binding_qualification"] = (
            pipeline_sha256_file(edit_binding_qualification)
        )
    if admission_qualification_path.is_file():
        registry["artifact_hashes"]["admission_qualification"] = pipeline_sha256_file(
            admission_qualification_path
        )
    if source_preview is not None and source_preview.is_file():
        registry["artifact_hashes"]["source_preview"] = pipeline_sha256_file(
            source_preview
        )
    reconstruction_evidence = registry.get("fusion360_reconstruction_evidence")
    if isinstance(reconstruction_evidence, dict):
        if source_key == "fusion360":
            reconstruction_evidence.update(
                {
                    "reconstruction_step_sha256": registry["artifact_hashes"][
                        "occ_reconstruction_step"
                    ],
                    "reconstruction_report_sha256": registry["artifact_hashes"][
                        "occ_reconstruction_report"
                    ],
                    "frozen_preview_sha256": registry["artifact_hashes"][
                        "source_preview"
                    ],
                }
            )
    registry["synchronized_artifact_contract"] = _synchronized_artifact_contract(
        registry, source_key
    )
    registry["selection_candidate_sha256"] = sha256_json(dict(selected))
    registry["selection_source_sha256"] = selected["source_sha256"]
    registry["materialization_status"] = "ready"
    registry["materialization_schema_version"] = MATERIALIZED_SOURCE_SCHEMA_VERSION
    temporary_record = temporary_root / "registry_record.json"
    write_json(temporary_record, registry)
    final_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary_root, final_root)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(record_path, registry)
    _validated_materialization_record(
        selected,
        repo_root=repo_root,
        output_root=output_root,
    )
    return record_path


def _expanded_materialization_candidates(
    slot: Mapping[str, Any], repo_root: Path
) -> list[dict[str, Any]]:
    raw_candidates = slot.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError(
            f"materialization slot has no candidates: {slot.get('item_id')}"
        )
    candidates = [dict(value) for value in raw_candidates if isinstance(value, Mapping)]
    if len(candidates) != len(raw_candidates):
        raise ValueError("materialization slot contains a non-object candidate")
    pool_ref = slot.get("shared_reserve_pool")
    if not isinstance(pool_ref, Mapping):
        return candidates
    raw_path = pool_ref.get("path")
    expected_hash = pool_ref.get("sha256")
    if not isinstance(raw_path, str) or not isinstance(expected_hash, str):
        raise ValueError("shared materialization reserve pool is unhashed")
    pool_path = Path(raw_path)
    if not pool_path.is_absolute():
        pool_path = repo_root / pool_path
    pool_path = pool_path.resolve()
    pool_path.relative_to(repo_root.resolve())
    if not pool_path.is_file() or sha256_file(pool_path) != expected_hash:
        raise ValueError("shared materialization reserve pool hash mismatch")
    matching = [
        value
        for value in read_jsonl(pool_path)
        if value.get("pool_id") == pool_ref.get("pool_id")
    ]
    if len(matching) != 1:
        raise ValueError("shared materialization reserve pool ID is not unique")
    pool = matching[0]
    raw_pool_candidates = pool.get("candidates")
    if not isinstance(raw_pool_candidates, list) or len(raw_pool_candidates) != int(
        pool.get("candidate_count", -1)
    ):
        raise ValueError("shared materialization reserve pool count mismatch")
    if len(raw_pool_candidates) != int(pool_ref.get("candidate_count", -1)):
        raise ValueError("slot shared materialization reserve count drifted")
    primary = candidates[0]
    source = str(primary["source_key"])
    tier = str(primary["complexity"]["tier"])
    if pool.get("source_key") != source or pool.get("complexity_tier") != tier:
        raise ValueError("shared materialization reserve pool is incompatible")
    rank_seed = (
        f"{pool_ref.get('selection_seed')}:{slot['item_id']}:shared-reserve-order"
    )
    ordered = sorted(
        raw_pool_candidates,
        key=lambda value: (
            hashlib.sha256(
                f"{rank_seed}:{value['candidate_id']}".encode("utf-8")
            ).hexdigest(),
            str(value["candidate_id"]),
        ),
    )
    for raw in ordered:
        if not isinstance(raw, Mapping):
            raise ValueError("shared materialization reserve is not an object")
        if (
            str(raw.get("source_key")) != source
            or str((raw.get("complexity") or {}).get("tier")) != tier
        ):
            raise ValueError("shared materialization reserve violates source/tier")
        record = deepcopy(dict(raw))
        for key in (
            "item_id",
            "selection_rank",
            "split",
            "split_group_id",
            "challenge_overlay",
        ):
            record[key] = primary[key]
        record["selection_authority"] = (
            "deterministic_source_native_frozen_shared_reserve"
        )
        record["materialization_activation_rank"] = len(candidates)
        record["materialization_quota_compatibility"] = "same_source_complexity_tier"
        candidate_cell = (
            str(record["source_key"]),
            (
                f"family:{record['native_metadata']['family']}"
                if source == "benchcad"
                else str(record["selection_stratum"])
            ),
            str(record["complexity"]["tier"]),
        )
        record["materialization_candidate_quota_cell"] = {
            "source_key": candidate_cell[0],
            "selection_stratum": candidate_cell[1],
            "complexity_tier": candidate_cell[2],
        }
        record["materialization_duplicate_compatibility"] = (
            "globally_claimed_unique_group"
        )
        record["materialization_reserve_sharing"] = "shared_claimed_pool"
        record["materialization_reserve_pool_id"] = pool["pool_id"]
        record["materialization_reserve_pool_sha256"] = expected_hash
        record["materialization_shared_claim_key"] = hashlib.sha256(
            (
                f"{source}|{record['near_duplicate_key']}|"
                f"{record['exact_duplicate_key']}"
            ).encode("utf-8")
        ).hexdigest()
        candidates.append(record)
    return candidates


def _acquire_shared_reserve_claim(
    *, output_root: Path, item_id: str, selected: Mapping[str, Any]
) -> tuple[bool, Path]:
    claim_key = str(selected.get("materialization_shared_claim_key") or "")
    if len(claim_key) != 64:
        raise ValueError("shared reserve candidate lacks a valid claim key")
    claim_dir = output_root / "shared_reserve_claims" / claim_key
    claim_record = claim_dir / "claim.json"
    claim_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        claim_dir.mkdir()
    except FileExistsError:
        for _ in range(20):
            if claim_record.is_file():
                break
            time.sleep(0.05)
        if not claim_record.is_file():
            raise RuntimeError("shared reserve claim exists without an owner record")
        owner = json.loads(claim_record.read_text(encoding="utf-8"))
        return owner.get("item_id") == item_id, claim_dir
    write_json(
        claim_record,
        {
            "schema_version": "cadengbench-p.shared-reserve-claim.v1",
            "claim_key": claim_key,
            "item_id": item_id,
            "candidate_id": selected.get("candidate_id"),
            "near_duplicate_key": selected.get("near_duplicate_key"),
            "exact_duplicate_key": selected.get("exact_duplicate_key"),
        },
    )
    return True, claim_dir


def _release_shared_reserve_claim(*, claim_dir: Path, item_id: str) -> None:
    claim_record = claim_dir / "claim.json"
    if not claim_record.is_file():
        return
    owner = json.loads(claim_record.read_text(encoding="utf-8"))
    if owner.get("item_id") == item_id:
        shutil.rmtree(claim_dir)


def materialize_selection_slot(
    *,
    slot: Mapping[str, Any],
    repo_root: Path,
    output_root: Path,
    benchcad_root: Path,
    futurecad_root: Path | None,
    fusion360_root: Path,
    timeout_seconds: int = 180,
) -> Path:
    item_id = str(slot["item_id"])
    candidates = _expanded_materialization_candidates(slot, repo_root)
    activation_path = output_root / "activated_selection" / f"{item_id}.json"
    if activation_path.is_file():
        selected = _validated_activation(slot, output_root, repo_root=repo_root)
        try:
            return materialize_selected_item(
                selected=selected,
                repo_root=repo_root,
                output_root=output_root,
                benchcad_root=benchcad_root,
                futurecad_root=futurecad_root,
                fusion360_root=fusion360_root,
                timeout_seconds=timeout_seconds,
            )
        except Exception:
            _cleanup_current_materialization_attempt(output_root, item_id)
            raise
    attempts = []
    for selected in candidates:
        claim_dir = None
        if selected.get("materialization_reserve_sharing") == "shared_claimed_pool":
            acquired, claim_dir = _acquire_shared_reserve_claim(
                output_root=output_root,
                item_id=item_id,
                selected=selected,
            )
            if not acquired:
                attempts.append(
                    {
                        "candidate_id": selected.get("candidate_id"),
                        "source_record_id": selected.get("source_record_id"),
                        "activation_rank": selected.get(
                            "materialization_activation_rank"
                        ),
                        "status": "skipped_claimed",
                        "error_type": "SharedReserveClaimConflict",
                        "error": "frozen shared reserve is owned by another slot",
                    }
                )
                continue
        try:
            record_path = materialize_selected_item(
                selected=selected,
                repo_root=repo_root,
                output_root=output_root,
                benchcad_root=benchcad_root,
                futurecad_root=futurecad_root,
                fusion360_root=fusion360_root,
                timeout_seconds=timeout_seconds,
            )
        except Exception as exc:
            _cleanup_current_materialization_attempt(output_root, item_id)
            if claim_dir is not None:
                _release_shared_reserve_claim(claim_dir=claim_dir, item_id=item_id)
            attempts.append(
                {
                    "candidate_id": selected.get("candidate_id"),
                    "source_record_id": selected.get("source_record_id"),
                    "activation_rank": selected.get("materialization_activation_rank"),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:2000],
                }
            )
            continue
        attempts.append(
            {
                "candidate_id": selected.get("candidate_id"),
                "source_record_id": selected.get("source_record_id"),
                "activation_rank": selected.get("materialization_activation_rank"),
                "status": "ready",
            }
        )
        activation = {
            "schema_version": "cadengbench-p.materialization-activation.v1",
            "item_id": item_id,
            "selection_rank": slot["selection_rank"],
            "selected_candidate_id": selected["candidate_id"],
            "activation_rank": selected.get("materialization_activation_rank", 0),
            "selected_record": selected,
            "attempts": attempts,
            "llm_used": False,
        }
        write_json(activation_path, activation)
        return record_path
    failure_path = output_root / "materialization_failures" / f"{item_id}.json"
    write_json(
        failure_path,
        {
            "schema_version": "cadengbench-p.materialization-slot-failure.v1",
            "item_id": item_id,
            "attempts": attempts,
            "llm_used": False,
        },
    )
    raise RuntimeError(
        f"all {len(candidates)} preassigned materialization candidates failed for {item_id}"
    )


def _cleanup_current_materialization_attempt(output_root: Path, item_id: str) -> None:
    temporary_root = output_root / ".materializing" / f"{item_id}.{os.getpid()}"
    if temporary_root.is_dir():
        shutil.rmtree(temporary_root)
    elif temporary_root.exists():
        temporary_root.unlink()


def _validated_activation(
    slot: Mapping[str, Any], output_root: Path, *, repo_root: Path | None = None
) -> dict[str, Any]:
    item_id = str(slot["item_id"])
    path = output_root / "activated_selection" / f"{item_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"materialization activation is missing: {item_id}")
    activation = json.loads(path.read_text(encoding="utf-8"))
    if (
        activation.get("schema_version")
        != "cadengbench-p.materialization-activation.v1"
    ):
        raise ValueError(f"invalid materialization activation schema: {item_id}")
    if activation.get("item_id") != item_id:
        raise ValueError(f"materialization activation item mismatch: {item_id}")
    if int(activation.get("selection_rank", -1)) != int(slot["selection_rank"]):
        raise ValueError(f"materialization activation rank mismatch: {item_id}")
    if activation.get("llm_used") is not False:
        raise ValueError(f"materialization activation used an LLM: {item_id}")
    selected = activation.get("selected_record")
    if not isinstance(selected, Mapping):
        raise ValueError(f"materialization activation lacks selected_record: {item_id}")
    candidates = (
        _expanded_materialization_candidates(slot, repo_root)
        if repo_root is not None
        else slot.get("candidates") or []
    )
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"materialization slot has no frozen candidates: {item_id}")
    normalized_candidates: list[Mapping[str, Any]] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            raise ValueError(
                f"materialization slot candidate is not an object: {item_id}:{index}"
            )
        if int(candidate.get("materialization_activation_rank", -1)) != index:
            raise ValueError(
                f"materialization slot candidate ranks are not contiguous: {item_id}:{index}"
            )
        normalized_candidates.append(candidate)
    matching_indices = [
        index
        for index, value in enumerate(normalized_candidates)
        if value.get("candidate_id") == activation.get("selected_candidate_id")
    ]
    if len(matching_indices) != 1:
        raise ValueError(
            f"materialization activation is not an exact frozen slot candidate: {item_id}"
        )
    selected_index = matching_indices[0]
    frozen_selected = normalized_candidates[selected_index]
    if dict(selected) != dict(frozen_selected):
        raise ValueError(
            f"materialization activation is not an exact frozen slot candidate: {item_id}"
        )
    expected_rank = int(frozen_selected["materialization_activation_rank"])
    if int(activation.get("activation_rank", -1)) != expected_rank:
        raise ValueError(
            f"materialization activation candidate rank mismatch: {item_id}"
        )
    attempts = activation.get("attempts")
    expected_candidates = normalized_candidates[: selected_index + 1]
    if not isinstance(attempts, list) or len(attempts) != len(expected_candidates):
        raise ValueError(
            f"materialization activation attempt ledger is invalid: {item_id}"
        )
    for index, (attempt, candidate) in enumerate(
        zip(attempts, expected_candidates, strict=True)
    ):
        if not isinstance(attempt, Mapping):
            raise ValueError(
                f"materialization activation attempt is not an object: {item_id}:{index}"
            )
        expected_status = "ready" if index == selected_index else None
        if (
            attempt.get("candidate_id") != candidate.get("candidate_id")
            or attempt.get("source_record_id") != candidate.get("source_record_id")
            or int(attempt.get("activation_rank", -1)) != index
            or (expected_status == "ready" and attempt.get("status") != expected_status)
            or (
                expected_status is None
                and attempt.get("status") not in {"failed", "skipped_claimed"}
            )
        ):
            raise ValueError(
                f"materialization activation attempt ledger is not the frozen candidate prefix: "
                f"{item_id}:{index}"
            )
        if expected_status is None and (
            not isinstance(attempt.get("error_type"), str)
            or not attempt.get("error_type")
            or not isinstance(attempt.get("error"), str)
            or not attempt.get("error")
        ):
            raise ValueError(
                f"materialization activation failure lacks evidence: {item_id}:{index}"
            )
    if selected.get("materialization_reserve_sharing") == "shared_claimed_pool":
        claim_key = selected.get("materialization_shared_claim_key")
        claim_record = (
            output_root / "shared_reserve_claims" / str(claim_key) / "claim.json"
        )
        if not claim_record.is_file():
            raise ValueError(f"shared reserve activation lacks its claim: {item_id}")
        owner = json.loads(claim_record.read_text(encoding="utf-8"))
        if owner.get("item_id") != item_id or owner.get("candidate_id") != selected.get(
            "candidate_id"
        ):
            raise ValueError(f"shared reserve activation claim mismatch: {item_id}")
    return dict(selected)


def _validated_materialization_record(
    selected: Mapping[str, Any],
    *,
    repo_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    item_id = str(selected["item_id"])
    path = output_root / "materialization_records" / f"{item_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"selected item is not materialized: {item_id}")
    internal = output_root / "source_items" / item_id / "registry_record.json"
    if not internal.is_file():
        raise RuntimeError(
            f"materialization internal registry is missing for {item_id}"
        )
    record = _read_materialization_record(path, item_id)
    internal_record = _read_materialization_record(internal, item_id)
    if internal_record != record:
        raise RuntimeError(f"materialization internal registry mismatch for {item_id}")
    return _validate_materialization_record_value(
        record,
        selected,
        repo_root=repo_root,
        output_root=output_root,
    )


def finalize_materialization(
    *,
    selection_manifest_path: Path,
    repo_root: Path,
    output_root: Path,
    registry_path: Path,
    catalog_path: Path,
    pipeline_config_path: Path,
    pipeline_output_root: str,
    task_prompt_template: Path,
) -> dict[str, Any]:
    selection_plan_manifest, primary_selected_path = verify_frozen_selection(
        selection_manifest_path, artifact_root=repo_root
    )
    plans = load_materialization_plan(selection_manifest_path, artifact_root=repo_root)
    selected = []
    for slot in plans:
        selected.append(_validated_activation(slot, output_root, repo_root=repo_root))
    selected.sort(key=lambda value: int(value["selection_rank"]))
    policy_path = _resolve_manifest_artifact(
        selection_manifest_path,
        selection_plan_manifest,
        "policy_path",
        "policy_sha256",
        artifact_root=repo_root,
    )
    census_path = _resolve_manifest_artifact(
        selection_manifest_path,
        selection_plan_manifest,
        "census_path",
        "census_sha256",
        artifact_root=repo_root,
    )
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    final_metrics = audit_activated_selection(
        census_path=census_path,
        selected=selected,
        policy=policy,
        qualification_manifest_path=_resolve_manifest_artifact(
            selection_manifest_path,
            selection_plan_manifest,
            "qualification_manifest_path",
            "qualification_manifest_sha256",
            artifact_root=repo_root,
        ),
        policy_path=policy_path,
        artifact_root=repo_root,
    )
    records = [
        _validated_materialization_record(
            value,
            repo_root=repo_root,
            output_root=output_root,
        )
        for value in selected
    ]
    if len(records) != int(selection_plan_manifest["target_size"]):
        raise AssertionError(
            "materialized registry does not contain exactly 1,800 items"
        )
    activated_selected_path = output_root / "activated_selected_items.jsonl"
    activated_split_path = output_root / "activated_split_manifest.json"
    activation_report_path = output_root / "materialization_activation_report.json"
    final_selection_manifest_path = output_root / "final_selection_manifest.json"
    _write_stable_jsonl(activated_selected_path, selected)
    activated_split = {
        "schema_version": "cadengbench-p.preannotation-split.v1",
        "dataset_version": selection_plan_manifest["dataset_version"],
        "split_seed": selection_plan_manifest["split_seed"],
        "groups": [
            {
                "item_id": value["item_id"],
                "source_key": value["source_key"],
                "source_record_id": value["source_record_id"],
                "split_group_id": value["split_group_id"],
                "split": value["split"],
                "challenge_overlay": value["challenge_overlay"],
            }
            for value in selected
        ],
        "cross_split_duplicate_groups": [],
        "llm_features_used": False,
    }
    _write_stable_json(activated_split_path, activated_split)
    maximum_activation_rank = max(
        (int(value.get("materialization_activation_rank", 0)) for value in selected),
        default=0,
    )
    activation_counts = {
        str(rank): sum(
            int(value.get("materialization_activation_rank", 0)) == rank
            for value in selected
        )
        for rank in range(maximum_activation_rank + 1)
    }
    activation_report = {
        "schema_version": "cadengbench-p.materialization-activation-report.v1",
        "dataset_version": selection_plan_manifest["dataset_version"],
        "item_count": len(selected),
        "primary_count": activation_counts.get("0", 0),
        "reserve_count": len(selected) - activation_counts.get("0", 0),
        "activation_rank_counts": activation_counts,
        "quota_audit": final_metrics,
        "llm_used": False,
        "annotation_started": False,
    }
    _write_stable_json(activation_report_path, activation_report)
    final_body = {
        key: value
        for key, value in selection_plan_manifest.items()
        if key != "manifest_sha256"
    }
    final_body.update(
        {
            "schema_version": "cadengbench-p.preannotation-selection-manifest.v2",
            "status": "frozen_before_annotation",
            "selection_stage": "activated_materializable_items",
            "parent_selection_manifest_sha256": selection_plan_manifest[
                "manifest_sha256"
            ],
            "selected_items_path": str(activated_selected_path),
            "selected_items_sha256": sha256_file(activated_selected_path),
            "split_manifest_path": str(activated_split_path),
            "split_manifest_sha256": sha256_file(activated_split_path),
            "activation_report_path": str(activation_report_path),
            "activation_report_sha256": sha256_file(activation_report_path),
            "primary_selection_report_path": selection_plan_manifest[
                "selection_report_path"
            ],
            "primary_selection_report_sha256": selection_plan_manifest[
                "selection_report_sha256"
            ],
            "selection_report_path": str(activation_report_path),
            "selection_report_sha256": sha256_file(activation_report_path),
            "metrics": final_metrics,
            "annotation_started": False,
            "llm_features_used": False,
        }
    )
    selection_manifest = {
        **final_body,
        "manifest_sha256": sha256_json(final_body),
    }
    _write_stable_json(final_selection_manifest_path, selection_manifest)
    selected_path = activated_selected_path
    registry = {
        "schema_version": "cadengbench-p.item-registry.v2",
        "items": sorted(records, key=lambda value: value["item_id"]),
    }
    catalog = build_bootstrap_catalog(
        registry["items"], str(selection_manifest["dataset_version"])
    )
    _write_stable_json(registry_path, registry)
    _write_stable_json(catalog_path, catalog)
    config, config_selection = build_pipeline_config(
        repo_root=repo_root,
        registry_path=registry_path,
        catalog_path=catalog_path,
        output_root=pipeline_output_root,
        dataset_version=str(selection_manifest["dataset_version"]),
        run_id="cadengbench_p_1800_v1",
        sample_size=None,
        selection_seed=str(selection_manifest["selection_seed"]),
        annotation_role_set=ROLE_SET_FUNCTIONAL_EDIT_INTENT_V2,
        functional_edit_authoring_policy=(
            repo_root
            / "configs/annotation/cadengbench_p_functional_edit_authoring_v2_1.json"
        ),
        functional_edit_execution_overlay=(
            repo_root
            / "configs/annotation/cadengbench_p_functional_edit_execution_v1.json"
        ),
        zero_to_cad_design_spec_required=True,
        preannotation_selection_required=True,
        engineering_scenario_catalog=None,
        task_prompt_template=task_prompt_template,
    )
    write_compiled_config(
        pipeline_config_path,
        pipeline_config_path.with_suffix(".selection.json"),
        config,
        config_selection,
    )
    pipeline_root = Path(pipeline_output_root)
    if not pipeline_root.is_absolute():
        pipeline_root = repo_root / pipeline_root
    evidence_root = pipeline_root / "governance" / "v2" / "preannotation_selection"
    evidence_root.mkdir(parents=True, exist_ok=True)

    def source_artifact(field: str) -> Path:
        path = Path(str(selection_manifest[field]))
        return path if path.is_absolute() else selection_manifest_path.parent / path

    frozen_sources = {
        "selection_manifest": final_selection_manifest_path,
        "selection_plan_manifest": selection_manifest_path,
        "selected_items": selected_path,
        "primary_selected_items": primary_selected_path,
        "selection_report": source_artifact("selection_report_path"),
        "split_manifest": source_artifact("split_manifest_path"),
        "materialization_plan": source_artifact("materialization_plan_path"),
        "activation_report": activation_report_path,
        "selection_policy": source_artifact("policy_path"),
        "candidate_census": source_artifact("census_path"),
        "candidate_census_contract": source_artifact("census_contract_path"),
    }
    if "source_staging_manifest_path" in selection_manifest:
        frozen_sources["source_staging_manifest"] = source_artifact(
            "source_staging_manifest_path"
        )
    frozen_copies = []
    for role, source in frozen_sources.items():
        suffix = source.suffix or ".bin"
        destination = evidence_root / f"{role}{suffix}"
        if destination.is_file():
            if sha256_file(destination) != sha256_file(source):
                raise FileExistsError(
                    f"pre-annotation evidence differs from frozen source: {destination}"
                )
        else:
            shutil.copy2(source, destination)
        frozen_copies.append(
            {
                "role": role,
                "path": destination.relative_to(repo_root).as_posix(),
                "sha256": sha256_file(destination),
                "bytes": destination.stat().st_size,
            }
        )
    preannotation_evidence = {
        "schema_version": "cadengbench-p.preannotation-selection-evidence.v1",
        "dataset_version": selection_manifest["dataset_version"],
        "status": "frozen_before_annotation",
        "target_size": selection_manifest["target_size"],
        "selection_manifest_sha256": selection_manifest["manifest_sha256"],
        "census_sha256": selection_manifest["census_sha256"],
        "llm_features_used": False,
        "artifacts": frozen_copies,
    }
    preannotation_evidence_path = (
        pipeline_root / "governance" / "v2" / "preannotation_selection_evidence.json"
    )
    _write_stable_json(preannotation_evidence_path, preannotation_evidence)
    report = {
        "schema_version": "cadengbench-p.materialization-final.v1",
        "dataset_version": selection_manifest["dataset_version"],
        "item_count": len(records),
        "registry_path": registry_path.relative_to(repo_root).as_posix(),
        "registry_sha256": pipeline_sha256_file(registry_path),
        "catalog_path": catalog_path.relative_to(repo_root).as_posix(),
        "catalog_sha256": pipeline_sha256_file(catalog_path),
        "pipeline_config_path": pipeline_config_path.relative_to(repo_root).as_posix(),
        "pipeline_config_sha256": pipeline_sha256_file(pipeline_config_path),
        "selection_manifest_path": final_selection_manifest_path.relative_to(
            repo_root
        ).as_posix(),
        "selection_manifest_sha256": selection_manifest["manifest_sha256"],
        "selection_plan_manifest_sha256": selection_plan_manifest["manifest_sha256"],
        "materialization_reserve_activation_count": activation_report["reserve_count"],
        "preannotation_evidence_path": preannotation_evidence_path.relative_to(
            repo_root
        ).as_posix(),
        "preannotation_evidence_sha256": pipeline_sha256_file(
            preannotation_evidence_path
        ),
    }
    _write_stable_json(output_root / "materialization_summary.json", report)
    return report
