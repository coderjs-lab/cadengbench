"""Convert FutureCAD feature-history JSON into executable CadQuery code.

The converter is intentionally deterministic. It does not ask an LLM to infer
geometry. Instead it emits a CadQuery script that replays the supported subset
of the FutureCAD JSON schema directly from the source feature tree.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any


SUPPORTED_NON_SKETCH_OPS = MappingProxyType(
    {
        "extrude": "feature_replay",
        "revolve": "feature_replay",
        "fillet": "entity_edge_replay",
        "chamfer": "entity_edge_replay",
        "shell": "entity_face_replay",
    }
)


@dataclass(frozen=True)
class FutureCadConversionResult:
    """Result metadata for one FutureCAD JSON-to-CadQuery conversion."""

    record_id: str
    complete: bool
    generated: bool
    supported_operations: tuple[str, ...]
    unsupported_operations: tuple[str, ...]
    warnings: tuple[str, ...]
    source: str
    source_strategy: str
    embedded_cadquery_field: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "complete": self.complete,
            "generated": self.generated,
            "source_strategy": self.source_strategy,
            "embedded_cadquery_field": self.embedded_cadquery_field,
            "supported_operations": list(self.supported_operations),
            "unsupported_operations": list(self.unsupported_operations),
            "warnings": list(self.warnings),
        }


def extract_embedded_cadquery_source(payload: dict[str, Any]) -> tuple[str, str] | None:
    """Return ``(field_path, source)`` when a payload carries CadQuery code.

    FutureCAD snapshots are not guaranteed to use one canonical key or a single
    string representation. Keep detection conservative: a field name is not
    enough unless the value also contains executable CadQuery markers.
    """

    def walk(value: Any, path: tuple[str, ...]) -> tuple[str, str] | None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = path + (str(key),)
                candidate_source = _coerce_cadquery_source_text(child)
                if candidate_source is not None and _looks_like_cadquery_source(candidate_source):
                    return "/".join(child_path), candidate_source
                found = walk(child, child_path)
                if found is not None:
                    return found
        elif isinstance(value, list):
            for index, child in enumerate(value):
                found = walk(child, path + (f"[{index}]",))
                if found is not None:
                    return found
        return None

    return walk(payload, ())


def _coerce_cadquery_source_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and all(isinstance(line, str) for line in value):
        return "\n".join(value)
    return None


def _looks_like_cadquery_source(source: str) -> bool:
    lowered = source.lower()
    has_import = "import cadquery" in lowered or "from cadquery import" in lowered
    has_cadquery_call = (
        "cq." in source
        or "cq.workplane" in lowered
        or "cadquery.workplane" in lowered
        or "cadquery." in lowered
    )
    return (
        (has_import and ("workplane(" in lowered or has_cadquery_call))
        or "cadquery as cq" in lowered
        or has_cadquery_call
    )


def futurecad_conversion_capabilities(payload: dict[str, Any]) -> dict[str, Any]:
    """Return supported and unsupported operation coverage for a payload."""

    embedded = extract_embedded_cadquery_source(payload)
    sequence = payload.get("sequence") or []
    operations = [
        step.get("type", "unknown")
        for step in sequence
        if isinstance(step, dict) and step.get("type") != "sketch"
    ]
    if embedded is not None:
        return {
            "operations": operations,
            "supported_operations": sorted(set(operations)),
            "unsupported_operations": [],
            "complete": True,
            "source_strategy": "embedded_cadquery",
            "embedded_cadquery_field": embedded[0],
        }
    supported = sorted({op for op in operations if op in SUPPORTED_NON_SKETCH_OPS})
    unsupported = sorted({op for op in operations if op not in SUPPORTED_NON_SKETCH_OPS})
    return {
        "operations": operations,
        "supported_operations": supported,
        "unsupported_operations": unsupported,
        "complete": bool(operations) and not unsupported,
        "source_strategy": "feature_replay",
        "embedded_cadquery_field": None,
    }


def _source_tuple3(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    try:
        if isinstance(value, dict):
            return (
                float(value.get("x", 0.0)),
                float(value.get("y", 0.0)),
                float(value.get("z", 0.0)),
            )
        padded = list(value) + [0.0, 0.0, 0.0]
        return (float(padded[0]), float(padded[1]), float(padded[2]))
    except (TypeError, ValueError):
        return None


def _source_bbox(points: list[tuple[float, float, float]]) -> dict[str, float] | None:
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    zs = [point[2] for point in points]
    return {
        "xmin": min(xs),
        "ymin": min(ys),
        "zmin": min(zs),
        "xmax": max(xs),
        "ymax": max(ys),
        "zmax": max(zs),
    }


def _source_entity_points(entity: dict[str, Any]) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    for key in ("start_point", "end_point", "center_point", "midpoint"):
        point = _source_tuple3(entity.get(key))
        if point is not None:
            points.append(point)
    return points


def _source_point_signature(point: tuple[float, float, float] | None) -> tuple[float, float, float] | None:
    if point is None:
        return None
    return tuple(round(float(component), 6) for component in point)


def _source_edge_signature(edge: dict[str, Any]) -> tuple[Any, ...]:
    edge_type = edge.get("type") or "unknown"
    start = _source_point_signature(_source_tuple3(edge.get("start_point")))
    end = _source_point_signature(_source_tuple3(edge.get("end_point")))
    center = _source_point_signature(_source_tuple3(edge.get("center_point")))
    midpoint = _source_point_signature(_source_tuple3(edge.get("midpoint")))
    if start is not None and end is not None:
        return (edge_type, tuple(sorted((start, end))))
    return (edge_type, center, midpoint)


def _source_edge_targets_with_anchors(
    edge_entities: list[dict[str, Any]],
    com_edges: list[Any],
) -> list[dict[str, Any]]:
    targets_by_signature: dict[tuple[Any, ...], dict[str, Any]] = {}
    ordered_signatures: list[tuple[Any, ...]] = []
    for index, edge in enumerate(edge_entities):
        signature = _source_edge_signature(edge)
        anchor = _source_tuple3(com_edges[index]) if index < len(com_edges) else None
        existing = targets_by_signature.get(signature)
        if existing is None:
            targets_by_signature[signature] = {"entity": edge, "anchor": anchor}
            ordered_signatures.append(signature)
            continue
        if existing.get("anchor") is None and anchor is not None:
            existing["anchor"] = anchor
            existing["entity"] = edge
    return [targets_by_signature[signature] for signature in ordered_signatures]


def _source_face_points(face: dict[str, Any]) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    for loop in face.get("loops") or []:
        for curve in loop.get("curves") or loop.get("loop_curves") or []:
            points.extend(_source_entity_points(curve))
    return points


def futurecad_source_geometry_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Summarize source geometry signals available in a FutureCAD JSON record.

    The local FutureCAD snapshot does not expose a top-level final B-Rep, but
    feature records do include sketch curves and selected face/edge targets for
    fillet, chamfer, and shell operations. This summary is intentionally
    conservative and JSON-serializable so audit reports can distinguish
    "generated and executable" from "generated with source target evidence."
    """

    features = payload.get("features") or {}
    operation_counts: dict[str, int] = {}
    sketch_curve_type_counts: dict[str, int] = {}
    target_edge_type_counts: dict[str, int] = {}
    target_face_curve_type_counts: dict[str, int] = {}
    target_points: list[tuple[float, float, float]] = []
    target_anchor_points: list[tuple[float, float, float]] = []
    sketch_points: list[tuple[float, float, float]] = []
    feature_summaries: list[dict[str, Any]] = []
    profile_count = 0
    loop_count = 0
    sketch_curve_count = 0
    edge_target_count = 0
    face_target_count = 0
    query_count = 0

    for step in payload.get("sequence") or []:
        if not isinstance(step, dict):
            continue
        feature_type = step.get("type") or "unknown"
        operation_counts[feature_type] = operation_counts.get(feature_type, 0) + 1
        feature = features.get(step.get("feature_id"))
        if not isinstance(feature, dict):
            feature_summaries.append(
                {
                    "feature_id": step.get("feature_id"),
                    "type": feature_type,
                    "missing": True,
                }
            )
            continue

        if feature_type == "sketch":
            profiles = list((feature.get("profiles") or {}).values())
            profile_count += len(profiles)
            for profile in profiles:
                for loop in profile.get("loops") or []:
                    loop_count += 1
                    for curve in loop.get("loop_curves") or []:
                        curve_type = curve.get("type") or "unknown"
                        sketch_curve_count += 1
                        sketch_curve_type_counts[curve_type] = (
                            sketch_curve_type_counts.get(curve_type, 0) + 1
                        )
                        sketch_points.extend(_source_entity_points(curve))
            continue

        entities = feature.get("entities") or {}
        com = feature.get("CoM") or {}
        edge_entities = entities.get("edges") or []
        face_entities = entities.get("faces") or []
        edge_targets = _source_edge_targets_with_anchors(edge_entities, com.get("edges") or [])
        edge_target_count += len(edge_targets)
        face_target_count += len(face_entities)
        query_count += len(feature.get("query") or [])
        for target in edge_targets:
            edge = target["entity"]
            edge_type = edge.get("type") or "unknown"
            target_edge_type_counts[edge_type] = target_edge_type_counts.get(edge_type, 0) + 1
            target_points.extend(_source_entity_points(edge))
            anchor_added = False
            point = target.get("anchor")
            if point is not None:
                target_points.append(point)
                target_anchor_points.append(point)
                anchor_added = True
            if not anchor_added:
                target_anchor_points.extend(_source_entity_points(edge))
        for index, face in enumerate(face_entities):
            target_points.extend(_source_face_points(face))
            anchor_added = False
            for loop in face.get("loops") or []:
                for curve in loop.get("curves") or loop.get("loop_curves") or []:
                    curve_type = curve.get("type") or "unknown"
                    target_face_curve_type_counts[curve_type] = (
                        target_face_curve_type_counts.get(curve_type, 0) + 1
                    )
            if index < len(com.get("faces") or []):
                point = _source_tuple3((com.get("faces") or [])[index])
                if point is not None:
                    target_points.append(point)
                    target_anchor_points.append(point)
                    anchor_added = True
            if not anchor_added:
                target_anchor_points.extend(_source_face_points(face))
        feature_summaries.append(
            {
                "feature_id": feature.get("id") or step.get("feature_id"),
                "type": feature_type,
                "edge_target_count": len(edge_targets),
                "face_target_count": len(face_entities),
                "query_count": len(feature.get("query") or []),
                "parameter_keys": sorted((feature.get("parameters") or {}).keys()),
            }
        )

    return {
        "operation_counts": dict(sorted(operation_counts.items())),
        "profile_count": profile_count,
        "loop_count": loop_count,
        "sketch_curve_count": sketch_curve_count,
        "sketch_curve_type_counts": dict(sorted(sketch_curve_type_counts.items())),
        "sketch_bbox": _source_bbox(sketch_points),
        "edge_target_count": edge_target_count,
        "face_target_count": face_target_count,
        "target_point_count": len(target_points),
        "target_bbox": _source_bbox(target_points),
        "target_anchor_point_count": len(target_anchor_points),
        "target_anchor_bbox": _source_bbox(target_anchor_points),
        "target_edge_type_counts": dict(sorted(target_edge_type_counts.items())),
        "target_face_curve_type_counts": dict(sorted(target_face_curve_type_counts.items())),
        "query_count": query_count,
        "feature_summaries": feature_summaries,
    }


def _bbox_contains(
    outer: dict[str, float] | None,
    inner: dict[str, float] | None,
    tolerance: float,
) -> bool | None:
    if outer is None or inner is None:
        return None
    return (
        inner["xmin"] >= outer["xmin"] - tolerance
        and inner["ymin"] >= outer["ymin"] - tolerance
        and inner["zmin"] >= outer["zmin"] - tolerance
        and inner["xmax"] <= outer["xmax"] + tolerance
        and inner["ymax"] <= outer["ymax"] + tolerance
        and inner["zmax"] <= outer["zmax"] + tolerance
    )


def _target_match_evidence_sufficient(target_matches: list[dict[str, Any]]) -> bool:
    if not target_matches:
        return False
    acceptable_quality = {"exact", "near", "loose"}
    for match in target_matches:
        target_count = int(match.get("target_count") or 0)
        matched_count = int(match.get("matched_count") or 0)
        if target_count and matched_count < target_count:
            return False
        if match.get("score_quality") not in acceptable_quality:
            return False
    return True


def compare_generated_to_source_geometry(
    source_summary: dict[str, Any],
    generated_stats: dict[str, Any],
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Return lightweight source-target consistency checks for generated CAD.

    This is not exact B-Rep equivalence. It checks whether source-selected
    feature targets are compatible with the generated shape's coarse geometry.
    """

    target_bbox = source_summary.get("target_anchor_bbox") or source_summary.get("target_bbox")
    generated_bbox = generated_stats.get("bbox")
    bbox_contains_targets = _bbox_contains(generated_bbox, target_bbox, tolerance)
    edge_target_count = int(source_summary.get("edge_target_count") or 0)
    face_target_count = int(source_summary.get("face_target_count") or 0)
    generated_edge_count = generated_stats.get("edge_count")
    generated_face_count = generated_stats.get("face_count")
    edge_targets_covered = (
        None
        if generated_edge_count is None
        else int(generated_edge_count) >= edge_target_count
    )
    face_targets_covered = (
        None
        if generated_face_count is None
        else int(generated_face_count) >= face_target_count
    )
    target_matches = (
        generated_stats.get("target_matches")
        or generated_stats.get("futurecad_target_matches")
        or []
    )
    target_match_evidence_sufficient = _target_match_evidence_sufficient(target_matches)
    bbox_failure_overridden = (
        bbox_contains_targets is False
        and target_match_evidence_sufficient
        and edge_targets_covered is not False
        and face_targets_covered is not False
    )
    effective_bbox_contains_targets = True if bbox_failure_overridden else bbox_contains_targets
    checks = [
        value
        for value in (
            effective_bbox_contains_targets,
            edge_targets_covered,
            face_targets_covered,
        )
        if value is not None
    ]
    if not checks:
        status = "insufficient_source_geometry"
    elif all(checks):
        status = "passed"
    else:
        status = "failed"
    return {
        "status": status,
        "tolerance": tolerance,
        "source_target_bbox": target_bbox,
        "source_full_target_bbox": source_summary.get("target_bbox"),
        "source_target_anchor_bbox": source_summary.get("target_anchor_bbox"),
        "generated_bbox": generated_bbox,
        "target_bbox_within_generated_bbox": bbox_contains_targets,
        "target_match_evidence_sufficient": target_match_evidence_sufficient,
        "bbox_failure_overridden_by_target_match_evidence": bbox_failure_overridden,
        "edge_target_count": edge_target_count,
        "generated_edge_count": generated_edge_count,
        "edge_targets_lte_generated_edges": edge_targets_covered,
        "face_target_count": face_target_count,
        "generated_face_count": generated_face_count,
        "face_targets_lte_generated_faces": face_targets_covered,
    }


def generate_futurecad_cadquery_source(
    payload: dict[str, Any],
    record_id: str = "futurecad_record",
) -> FutureCadConversionResult:
    """Generate a self-contained CadQuery script for a FutureCAD payload.

    The emitted script defines ``result`` as a CadQuery object. Histories with
    unsupported operations still generate partial executable code and expose
    ``FUTURECAD_UNSUPPORTED`` inside the generated module.
    """

    capabilities = futurecad_conversion_capabilities(payload)
    warnings = []
    if capabilities["unsupported_operations"]:
        warnings.append(
            "Generated CadQuery replays supported operations only; unsupported "
            "operations are recorded in FUTURECAD_UNSUPPORTED."
        )
    if not capabilities["operations"]:
        warnings.append("No non-sketch construction operation was found.")

    embedded = extract_embedded_cadquery_source(payload)
    if embedded is not None:
        field_path, embedded_source = embedded
        warnings.append(
            "Used embedded CadQuery source from the FutureCAD JSON; "
            "feature-replay support status was not used for completeness."
        )
        source = _render_embedded_source(payload, record_id, field_path, embedded_source)
    else:
        source = _render_source(payload, record_id)
    return FutureCadConversionResult(
        record_id=record_id,
        complete=capabilities["complete"],
        generated=True,
        supported_operations=tuple(capabilities["supported_operations"]),
        unsupported_operations=tuple(capabilities["unsupported_operations"]),
        warnings=tuple(warnings),
        source=source,
        source_strategy=capabilities["source_strategy"],
        embedded_cadquery_field=capabilities["embedded_cadquery_field"],
    )


def convert_futurecad_file(
    json_path: Path,
    output_path: Path,
    record_id: str | None = None,
) -> FutureCadConversionResult:
    """Convert a FutureCAD JSON file and write the generated CadQuery script."""

    payload = json.loads(json_path.read_text())
    result = generate_futurecad_cadquery_source(payload, record_id or json_path.stem)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.source)
    return result


def validate_generated_cadquery_source(source: str) -> dict[str, Any]:
    """Execute generated source and return lightweight CadQuery shape stats."""

    namespace: dict[str, Any] = {}
    exec(compile(source, "<futurecad_generated_cadquery>", "exec"), namespace)
    result = namespace.get("result")
    if result is None:
        raise ValueError("Generated CadQuery source did not define result.")
    value = result.val() if hasattr(result, "val") else result
    solids = result.solids().vals() if hasattr(result, "solids") else []
    bbox = value.BoundingBox() if hasattr(value, "BoundingBox") else None
    direct_valid = bool(value.isValid()) if hasattr(value, "isValid") else None
    multi_solid_valid = bool(solids) and all(
        bool(solid.isValid()) and abs(float(solid.Volume())) > 0 for solid in solids
    )
    return {
        "volume": abs(float(value.Volume())) if hasattr(value, "Volume") else None,
        "bbox": None
        if bbox is None
        else {
            "xmin": float(bbox.xmin),
            "ymin": float(bbox.ymin),
            "zmin": float(bbox.zmin),
            "xmax": float(bbox.xmax),
            "ymax": float(bbox.ymax),
            "zmax": float(bbox.zmax),
        },
        "surface_area": float(value.Area()) if hasattr(value, "Area") else None,
        "face_count": len(value.Faces()) if hasattr(value, "Faces") else None,
        "edge_count": len(value.Edges()) if hasattr(value, "Edges") else None,
        "is_valid": bool(direct_valid or multi_solid_valid) if direct_valid is not None else None,
        "direct_shape_valid": direct_valid,
        "multi_solid_valid": multi_solid_valid,
        "solid_count": len(solids),
        "unsupported": namespace.get("FUTURECAD_UNSUPPORTED", []),
        "repairs": namespace.get("FUTURECAD_REPAIRS", []),
        "runtime_complete": not namespace.get("FUTURECAD_UNSUPPORTED", []),
        "target_matches": namespace.get("FUTURECAD_TARGET_MATCHES", []),
    }


def _render_embedded_source(
    payload: dict[str, Any],
    record_id: str,
    field_path: str,
    embedded_source: str,
) -> str:
    payload_json = json.dumps(payload, indent=2, sort_keys=True)
    return f'''"""Embedded CadQuery source for FutureCAD record {record_id}.

Generated by cadengbench.futurecad_to_cadquery.
The embedded CadQuery field is treated as the source CAD script.
"""

from __future__ import annotations

import cadquery as cq
import json


FUTURECAD_RECORD_ID = {record_id!r}
FUTURECAD_MODEL = json.loads({payload_json!r})
FUTURECAD_UNSUPPORTED = []
FUTURECAD_REPAIRS = []
FUTURECAD_TARGET_MATCHES = []
FUTURECAD_SOURCE_STRATEGY = "embedded_cadquery"
FUTURECAD_EMBEDDED_CADQUERY_FIELD = {field_path!r}


def show_object(*args, **kwargs):
    """CadQuery-editor compatibility hook for scripts that call show_object."""


# ---- Begin embedded FutureCAD CadQuery source ----
{embedded_source}
# ---- End embedded FutureCAD CadQuery source ----


if "result" not in globals() and "build" in globals():
    result = build()
if "result" not in globals():
    for _futurecad_candidate_name in ("model", "part", "shape", "solid", "cq_model"):
        if _futurecad_candidate_name in globals():
            result = globals()[_futurecad_candidate_name]
            break
if "result" not in globals():
    raise ValueError(
        "Embedded FutureCAD CadQuery source did not define result, build(), "
        "model, part, shape, solid, or cq_model."
    )
'''


def _render_source(payload: dict[str, Any], record_id: str) -> str:
    payload_json = json.dumps(payload, indent=2, sort_keys=True)
    return f'''"""Generated CadQuery replay for FutureCAD record {record_id}.

Generated by cadengbench.futurecad_to_cadquery.
The embedded FutureCAD JSON remains the source of truth for parameters.
"""

from __future__ import annotations

import cadquery as cq
import itertools
import json


FUTURECAD_RECORD_ID = {record_id!r}
FUTURECAD_MODEL = json.loads({payload_json!r})
FUTURECAD_UNSUPPORTED = []
FUTURECAD_REPAIRS = []
FUTURECAD_TARGET_MATCHES = []


def _tuple3(value, default=(0.0, 0.0, 0.0)):
    if value is None:
        return tuple(float(v) for v in default)
    if isinstance(value, dict):
        return (float(value.get("x", 0.0)), float(value.get("y", 0.0)), float(value.get("z", 0.0)))
    padded = list(value) + [0.0, 0.0, 0.0]
    return (float(padded[0]), float(padded[1]), float(padded[2]))


def _tuple2(value):
    padded = list(value) + [0.0, 0.0]
    return (float(padded[0]), float(padded[1]))


def _close2(a, b, eps=1e-5):
    return abs(a[0] - b[0]) <= eps and abs(a[1] - b[1]) <= eps


def _distance2(a, b):
    return sum((float(a[index]) - float(b[index])) ** 2 for index in range(2)) ** 0.5


def _distance3(a, b):
    return sum((float(a[index]) - float(b[index])) ** 2 for index in range(3)) ** 0.5


def _add3(a, b):
    return tuple(float(a[index]) + float(b[index]) for index in range(3))


def _sub3(a, b):
    return tuple(float(a[index]) - float(b[index]) for index in range(3))


def _mul3(a, scale):
    return tuple(float(a[index]) * float(scale) for index in range(3))


def _normalize3(vector):
    length = _distance3(vector, (0.0, 0.0, 0.0))
    if length <= 1e-12:
        return None
    return tuple(float(component) / length for component in vector)


def _vector_tuple(vector):
    return (float(vector.x), float(vector.y), float(vector.z))


def _curve_start(curve):
    if "start_point" not in curve:
        return None
    return _tuple2(curve["start_point"])


def _curve_end(curve):
    if "end_point" not in curve:
        return None
    return _tuple2(curve["end_point"])


def _reverse_curve(curve):
    curve = dict(curve)
    if "start_point" in curve and "end_point" in curve:
        curve["start_point"], curve["end_point"] = curve["end_point"], curve["start_point"]
    if "start_point_id" in curve and "end_point_id" in curve:
        curve["start_point_id"], curve["end_point_id"] = curve["end_point_id"], curve["start_point_id"]
    if "interpolated_points" in curve:
        curve["interpolated_points"] = list(reversed(curve["interpolated_points"]))
    return curve


def _ordered_curves(curves):
    curves = [dict(curve) for curve in curves]
    if len(curves) <= 1:
        return curves
    if any(_curve_start(curve) is None or _curve_end(curve) is None for curve in curves):
        return curves
    ordered = [curves.pop(0)]
    while curves:
        current_end = _curve_end(ordered[-1])
        match_index = None
        reverse = False
        for index, curve in enumerate(curves):
            if _close2(_curve_start(curve), current_end):
                match_index = index
                break
            if _close2(_curve_end(curve), current_end):
                match_index = index
                reverse = True
                break
        if match_index is None:
            ordered.extend(curves)
            break
        next_curve = curves.pop(match_index)
        ordered.append(_reverse_curve(next_curve) if reverse else next_curve)
    return ordered


def _make_plane(sketch):
    plane_spec = sketch.get("plane") or {{}}
    origin = _tuple3(plane_spec.get("origin"), (0.0, 0.0, 0.0))
    x_dir = _tuple3(plane_spec.get("x"), (1.0, 0.0, 0.0))
    normal = _tuple3(plane_spec.get("normal"), (0.0, 0.0, 1.0))
    return cq.Plane(origin=origin, xDir=x_dir, normal=normal)


def _plane_normal(sketch):
    return _tuple3((sketch.get("plane") or {{}}).get("normal"), (0.0, 0.0, 1.0))


def _plane_local_tuple(plane, world_point):
    local = plane.toLocalCoords(cq.Vector(*world_point)).toTuple()
    return tuple(float(component) for component in local)


def _midpoint3(start, end):
    return tuple((start[index] + end[index]) / 2.0 for index in range(3))


def _edge_target_point(edge_spec, com=None):
    if com is not None:
        return _tuple3(com)
    edge_type = edge_spec.get("type")
    if edge_type == "Circle3D" and edge_spec.get("center_point") is not None:
        return _tuple3(edge_spec["center_point"])
    if edge_type == "Arc3D" and edge_spec.get("midpoint") is not None:
        return _tuple3(edge_spec["midpoint"])
    if edge_spec.get("start_point") is not None and edge_spec.get("end_point") is not None:
        return _midpoint3(_tuple3(edge_spec["start_point"]), _tuple3(edge_spec["end_point"]))
    if edge_spec.get("center_point") is not None:
        return _tuple3(edge_spec["center_point"])
    return (0.0, 0.0, 0.0)


def _face_target_point(face_spec, com=None):
    if com is not None:
        return _tuple3(com)
    loops = face_spec.get("loops") or []
    points = []
    for loop in loops:
        for curve in loop.get("curves", []):
            if curve.get("center_point") is not None:
                points.append(_tuple3(curve["center_point"]))
            if curve.get("start_point") is not None:
                points.append(_tuple3(curve["start_point"]))
            if curve.get("end_point") is not None:
                points.append(_tuple3(curve["end_point"]))
    if not points:
        return (0.0, 0.0, 0.0)
    return tuple(sum(point[index] for point in points) / len(points) for index in range(3))


def _edge_radius(shape):
    try:
        return float(shape.radius())
    except Exception:
        return None


def _vertex3(point):
    return cq.Vertex.makeVertex(float(point[0]), float(point[1]), float(point[2]))


def _shape_distance_to_point(shape, point):
    try:
        return float(shape.distance(_vertex3(point)))
    except Exception:
        try:
            return _distance3(_vector_tuple(shape.Center()), point)
        except Exception:
            return float("inf")


def _edge_reference_points(edge_spec, target_point):
    points = [target_point]
    for key in ("midpoint", "start_point", "end_point", "center_point"):
        if edge_spec.get(key) is not None:
            points.append(_tuple3(edge_spec[key]))
    return points


def _edge_inferred_radius(edge_spec):
    if edge_spec.get("center_point") is not None:
        center = _tuple3(edge_spec["center_point"])
        for key in ("midpoint", "start_point", "end_point"):
            if edge_spec.get(key) is not None:
                radius = _distance3(center, _tuple3(edge_spec[key]))
                if radius > 1e-9:
                    return radius
    radius = edge_spec.get("radius")
    if radius is not None:
        radius = float(radius)
        if radius > 1.0:
            return radius
    return None


def _edge_endpoint_score(shape, edge_spec):
    if edge_spec.get("start_point") is None or edge_spec.get("end_point") is None:
        return 0.0
    try:
        start = _tuple3(edge_spec["start_point"])
        end = _tuple3(edge_spec["end_point"])
        shape_start = _vector_tuple(shape.startPoint())
        shape_end = _vector_tuple(shape.endPoint())
    except Exception:
        return 0.0
    direct = _distance3(start, shape_start) + _distance3(end, shape_end)
    reverse = _distance3(start, shape_end) + _distance3(end, shape_start)
    return min(direct, reverse)


def _edge_match_score(shape, target):
    edge_spec = target["entity"]
    target_point = target["point"]
    try:
        shape_center = _vector_tuple(shape.Center())
    except Exception:
        return float("inf")
    score = _distance3(shape_center, target_point)
    edge_type = edge_spec.get("type")
    try:
        shape_type = shape.geomType()
    except Exception:
        shape_type = "unknown"
    if edge_type == "Line3D" and shape_type != "LINE":
        score += 1000.0
    if edge_type in {{"Circle3D", "Arc3D"}} and shape_type != "CIRCLE":
        score += 1000.0
    reference_distances = [
        _shape_distance_to_point(shape, point)
        for point in _edge_reference_points(edge_spec, target_point)
    ]
    finite_reference_distances = [
        distance for distance in reference_distances if distance != float("inf")
    ]
    if finite_reference_distances:
        score = min(score, min(finite_reference_distances))
    if edge_type == "Arc3D":
        arc_distances = []
        for key in ("midpoint", "start_point", "end_point"):
            if edge_spec.get(key) is not None:
                distance = _shape_distance_to_point(shape, _tuple3(edge_spec[key]))
                if distance != float("inf"):
                    arc_distances.append(distance)
        if arc_distances:
            score += sum(arc_distances) / len(arc_distances)
    inferred_radius = _edge_inferred_radius(edge_spec)
    if edge_type in {{"Circle3D", "Arc3D"}} and inferred_radius is not None:
        radius = _edge_radius(shape)
        if radius is not None:
            score += abs(radius - inferred_radius)
    score += 0.25 * _edge_endpoint_score(shape, edge_spec)
    return score


def _curve_normal(curve):
    if curve.get("normal") is not None:
        return _tuple3(curve["normal"])
    return None


def _face_target_normal(face_spec):
    for loop in face_spec.get("loops", []):
        for curve in loop.get("curves", []):
            normal = _curve_normal(curve)
            if normal is not None:
                return normal
    return None


def _face_curve_types(face_spec):
    curve_types = set()
    for loop in face_spec.get("loops", []):
        for curve in loop.get("curves", []) or loop.get("loop_curves", []):
            curve_types.add(curve.get("type"))
    return curve_types


def _dot3(a, b):
    return sum(float(a[index]) * float(b[index]) for index in range(3))


def _face_match_score(shape, target):
    face_spec = target.get("entity") or {{}}
    target_point = target["point"]
    try:
        center_distance = _distance3(_vector_tuple(shape.Center()), target_point)
    except Exception:
        return float("inf")
    surface_distance = _shape_distance_to_point(shape, target_point)
    score = min(center_distance, surface_distance)
    if surface_distance != float("inf"):
        score += 0.05 * center_distance
    try:
        shape_type = shape.geomType()
    except Exception:
        shape_type = "unknown"
    curve_types = _face_curve_types(face_spec)
    if "Circle3D" in curve_types and shape_type not in {{"CYLINDER", "CONE", "SPHERE", "TORUS"}}:
        score += 1000.0
    target_normal = target.get("normal")
    if target_normal is not None and not ("Circle3D" in curve_types and shape_type == "CYLINDER"):
        try:
            shape_normal = _vector_tuple(shape.normalAt())
            normal_dot = abs(_dot3(shape_normal, target_normal))
            score += 25.0 * (1.0 - min(1.0, normal_dot))
        except Exception:
            score += 1000.0
    return score


def _object_value(result_object):
    return result_object.val() if hasattr(result_object, "val") else result_object


def _object_volume(result_object):
    try:
        return abs(float(_object_value(result_object).Volume()))
    except Exception:
        return 0.0


def _object_is_valid(result_object):
    try:
        value = _object_value(result_object)
        if hasattr(value, "isValid") and value.isValid():
            return True
    except Exception:
        pass
    try:
        solids = result_object.solids().vals()
        return bool(solids) and all(solid.isValid() and float(solid.Volume()) > 0 for solid in solids)
    except Exception:
        return False


def _object_solid_count(result_object):
    try:
        return len(result_object.solids().vals())
    except Exception:
        return 0


def _object_bbox(result_object):
    try:
        bbox = _object_value(result_object).BoundingBox()
        return (bbox.xmin, bbox.xmax, bbox.ymin, bbox.ymax, bbox.zmin, bbox.zmax)
    except Exception:
        return None


def _bbox_delta(first, second):
    if first is None or second is None:
        return float("inf")
    return max(abs(float(first[index]) - float(second[index])) for index in range(6))


def _shell_candidate_score(before_bbox, shell_object, candidate_thickness, kind):
    bbox_delta = _bbox_delta(before_bbox, _object_bbox(shell_object))
    try:
        face_count = len(shell_object.faces().vals())
    except Exception:
        face_count = 100000
    try:
        edge_count = len(shell_object.edges().vals())
    except Exception:
        edge_count = 100000
    inward_penalty = 0.0 if candidate_thickness < 0 else 1.0
    kind_penalty = 0.0 if kind == "intersection" else 0.01
    return bbox_delta * 1000.0 + inward_penalty + kind_penalty + face_count * 1e-4 + edge_count * 1e-5


def _repair_invalid_object(result_object, feature_id=None, operation_type=None):
    if _object_is_valid(result_object):
        return result_object
    before_volume = _object_volume(result_object)
    if before_volume <= 0:
        return result_object
    try:
        fixed = _object_value(result_object).fix()
    except Exception:
        return result_object
    try:
        after_volume = abs(float(fixed.Volume()))
        volume_delta = abs(after_volume - before_volume)
        relative_delta = volume_delta / max(abs(before_volume), 1.0)
        if fixed.isValid() and after_volume > 0 and relative_delta <= 1e-6:
            FUTURECAD_REPAIRS.append(
                {{
                    "feature": feature_id,
                    "type": operation_type,
                    "repair": "occ_shape_fix",
                    "before_volume": before_volume,
                    "after_volume": after_volume,
                    "relative_volume_delta": relative_delta,
                }}
            )
            return cq.Workplane(obj=fixed)
    except Exception:
        return result_object
    return result_object


class _FutureCadEdgeSelector(cq.Selector):
    def __init__(self, targets):
        self.targets = targets

    def filter(self, objectList):
        objects = list(objectList)
        selected = []
        used = set()
        for target in self.targets:
            best_index = None
            best_score = float("inf")
            for index, shape in enumerate(objects):
                if index in used:
                    continue
                score = _edge_match_score(shape, target)
                if score < best_score:
                    best_score = score
                    best_index = index
            if best_index is not None:
                used.add(best_index)
                selected.append(objects[best_index])
        return selected


class _FutureCadFixedEdgeSelector(cq.Selector):
    def __init__(self, edges):
        self.edges = list(edges)

    def filter(self, objectList):
        return self.edges


class _FutureCadFaceSelector(cq.Selector):
    def __init__(self, targets):
        self.targets = targets

    def filter(self, objectList):
        objects = list(objectList)
        selected = []
        used = set()
        for target in self.targets:
            best_index = None
            best_score = float("inf")
            for index, shape in enumerate(objects):
                if index in used:
                    continue
                score = _face_match_score(shape, target)
                if score < best_score:
                    best_score = score
                    best_index = index
            if best_index is not None:
                used.add(best_index)
                selected.append(objects[best_index])
        return selected


class _FutureCadFixedFaceSelector(cq.Selector):
    def __init__(self, faces):
        self.faces = list(faces)

    def filter(self, objectList):
        return self.faces


def _target_point_signature(point):
    if point is None:
        return None
    return tuple(round(float(component), 6) for component in point)


def _target_edge_signature(edge_spec):
    edge_type = edge_spec.get("type") or "unknown"
    start = _target_point_signature(_tuple3(edge_spec.get("start_point"))) if edge_spec.get("start_point") is not None else None
    end = _target_point_signature(_tuple3(edge_spec.get("end_point"))) if edge_spec.get("end_point") is not None else None
    center = _target_point_signature(_tuple3(edge_spec.get("center_point"))) if edge_spec.get("center_point") is not None else None
    midpoint = _target_point_signature(_tuple3(edge_spec.get("midpoint"))) if edge_spec.get("midpoint") is not None else None
    if start is not None and end is not None:
        return (edge_type, tuple(sorted((start, end))))
    return (edge_type, center, midpoint)


def _edge_targets(feature):
    entities = feature.get("entities") or {{}}
    com_edges = ((feature.get("CoM") or {{}}).get("edges") or [])
    targets_by_signature = {{}}
    ordered_signatures = []
    for index, edge_spec in enumerate(entities.get("edges") or []):
        com = com_edges[index] if index < len(com_edges) else None
        signature = _target_edge_signature(edge_spec)
        existing = targets_by_signature.get(signature)
        if existing is None:
            targets_by_signature[signature] = {{"entity": edge_spec, "com": com}}
            ordered_signatures.append(signature)
            continue
        if existing.get("com") is None and com is not None:
            existing["entity"] = edge_spec
            existing["com"] = com
    return [
        {{"entity": targets_by_signature[signature]["entity"], "point": _edge_target_point(targets_by_signature[signature]["entity"], targets_by_signature[signature].get("com"))}}
        for signature in ordered_signatures
    ]


def _face_targets(feature):
    entities = feature.get("entities") or {{}}
    com_faces = ((feature.get("CoM") or {{}}).get("faces") or [])
    targets = []
    for index, face_spec in enumerate(entities.get("faces") or []):
        com = com_faces[index] if index < len(com_faces) else None
        targets.append(
            {{
                "entity": face_spec,
                "point": _face_target_point(face_spec, com),
                "normal": _face_target_normal(face_spec),
            }}
        )
    return targets


def _edge_candidate_limit(target_count):
    if target_count <= 1:
        return 12
    if target_count == 2:
        return 8
    return 5


def _edge_combination_attempt_limit(target_count):
    if target_count <= 1:
        return 80
    if target_count == 2:
        return 80
    if target_count == 3:
        return 50
    return 24


def _ranked_edge_candidates(result_object, targets, max_candidates=None):
    if max_candidates is None:
        max_candidates = _edge_candidate_limit(len(targets))
    edges = list(result_object.edges().vals())
    ranked = []
    for target in targets:
        scored = sorted(
            (_edge_match_score(edge, target), index, edge)
            for index, edge in enumerate(edges)
        )
        ranked.append(scored[:max_candidates])
    return ranked


def _face_candidate_limit(target_count):
    if target_count <= 1:
        return 12
    if target_count == 2:
        return 8
    return 5


def _ranked_face_candidates(result_object, targets, max_candidates=None):
    if max_candidates is None:
        max_candidates = _face_candidate_limit(len(targets))
    faces = list(result_object.faces().vals())
    ranked = []
    for target in targets:
        scored = sorted(
            (_face_match_score(face, target), index, face)
            for index, face in enumerate(faces)
        )
        ranked.append(scored[:max_candidates])
    return ranked


def _shape_geom_type(shape):
    try:
        return shape.geomType()
    except Exception:
        return "unknown"


def _shape_center_tuple(shape):
    try:
        return _vector_tuple(shape.Center())
    except Exception:
        return None


def _match_score_quality(score):
    if score == float("inf"):
        return "no_candidate"
    if score <= 1e-5:
        return "exact"
    if score <= 1e-2:
        return "near"
    if score <= 1.0:
        return "loose"
    return "weak"


def _target_point_tuple(target):
    point = target.get("point")
    if point is None:
        return None
    return tuple(float(component) for component in point)


def _record_edge_target_match(result_object, targets, feature_id, operation_type):
    if not targets:
        return None
    ranked = _ranked_edge_candidates(result_object, targets, max_candidates=1)
    target_reports = []
    finite_scores = []
    for target_index, entries in enumerate(ranked):
        target = targets[target_index]
        if entries:
            score, edge_index, edge = entries[0]
            if score != float("inf"):
                finite_scores.append(float(score))
            target_point = _target_point_tuple(target)
            shape_center = _shape_center_tuple(edge)
            target_point_distance = (
                None
                if target_point is None or shape_center is None
                else _distance3(shape_center, target_point)
            )
            target_reports.append(
                {{
                    "target_index": target_index,
                    "target_type": target["entity"].get("type"),
                    "target_point": target_point,
                    "target_point_distance": target_point_distance,
                    "best_score": float(score),
                    "score_quality": _match_score_quality(score),
                    "edge_index": int(edge_index),
                    "shape_type": _shape_geom_type(edge),
                    "shape_center": shape_center,
                    "shape_radius": _edge_radius(edge),
                }}
            )
        else:
            target_reports.append(
                {{
                    "target_index": target_index,
                    "target_type": target["entity"].get("type"),
                    "target_point": _target_point_tuple(target),
                    "best_score": None,
                    "score_quality": "no_candidate",
                }}
            )
    record = {{
        "feature": feature_id,
        "type": operation_type,
        "target_kind": "edge",
        "target_count": len(targets),
        "matched_count": len(finite_scores),
        "max_best_score": max(finite_scores) if finite_scores else None,
        "score_quality": _match_score_quality(max(finite_scores)) if finite_scores else "no_candidate",
        "targets": target_reports,
    }}
    FUTURECAD_TARGET_MATCHES.append(record)
    return record


def _record_face_target_match(result_object, targets, feature_id, operation_type):
    if not targets:
        return None
    ranked = _ranked_face_candidates(result_object, targets, max_candidates=1)
    target_reports = []
    finite_scores = []
    for target_index, entries in enumerate(ranked):
        target = targets[target_index]
        if entries:
            score, face_index, face = entries[0]
            if score != float("inf"):
                finite_scores.append(float(score))
            target_point = _target_point_tuple(target)
            shape_center = _shape_center_tuple(face)
            target_point_distance = (
                None
                if target_point is None or shape_center is None
                else _distance3(shape_center, target_point)
            )
            target_reports.append(
                {{
                    "target_index": target_index,
                    "target_point": target_point,
                    "target_point_distance": target_point_distance,
                    "target_normal": target.get("normal"),
                    "best_score": float(score),
                    "score_quality": _match_score_quality(score),
                    "face_index": int(face_index),
                    "shape_type": _shape_geom_type(face),
                    "shape_center": shape_center,
                    "shape_normal": _face_normal(face),
                }}
            )
        else:
            target_reports.append(
                {{
                    "target_index": target_index,
                    "target_point": _target_point_tuple(target),
                    "target_normal": target.get("normal"),
                    "best_score": None,
                    "score_quality": "no_candidate",
                }}
            )
    record = {{
        "feature": feature_id,
        "type": operation_type,
        "target_kind": "face",
        "target_count": len(targets),
        "matched_count": len(finite_scores),
        "max_best_score": max(finite_scores) if finite_scores else None,
        "score_quality": _match_score_quality(max(finite_scores)) if finite_scores else "no_candidate",
        "targets": target_reports,
    }}
    FUTURECAD_TARGET_MATCHES.append(record)
    return record


def _run_edge_operation(result_object, selected_edges, amount, operation_type):
    selected = result_object.edges(_FutureCadFixedEdgeSelector(selected_edges))
    if operation_type == "fillet":
        return selected.fillet(amount)
    if operation_type == "chamfer":
        return selected.chamfer(amount)
    raise ValueError(f"Unsupported edge operation: {{operation_type}}")


def _unique_directions(directions):
    unique = []
    for direction in directions:
        if direction is None:
            continue
        if any(_distance3(direction, existing) <= 1e-6 for existing in unique):
            continue
        unique.append(direction)
    return unique


def _line_chamfer_side_candidates(p1, p2):
    direction = _normalize3(_sub3(p2, p1))
    if direction is None:
        return []
    horizontal_perp = _normalize3((-direction[1], direction[0], 0.0))
    midpoint = _mul3(_add3(p1, p2), 0.5)
    toward_origin = _normalize3((-midpoint[0], -midpoint[1], 0.0))
    candidates = [
        horizontal_perp,
        _mul3(horizontal_perp, -1.0) if horizontal_perp is not None else None,
        toward_origin,
        _mul3(toward_origin, -1.0) if toward_origin is not None else None,
    ]
    return _unique_directions(candidates)


def _line_chamfer_cut_tool(p1, p2, side, amount):
    direction = _normalize3(_sub3(p2, p1))
    if direction is None:
        raise ValueError("Cannot build chamfer cut tool for zero-length line edge.")
    extension = max(0.2, amount * 0.75)
    down = (0.0, 0.0, -1.0)
    start = _add3(p1, _mul3(direction, -extension))
    end = _add3(p2, _mul3(direction, extension))
    start_triangle = [start, _add3(start, _mul3(side, amount)), _add3(start, _mul3(down, amount))]
    end_triangle = [end, _add3(end, _mul3(side, amount)), _add3(end, _mul3(down, amount))]
    start_wire = cq.Wire.makePolygon([cq.Vector(*point) for point in start_triangle + [start_triangle[0]]])
    end_wire = cq.Wire.makePolygon([cq.Vector(*point) for point in end_triangle + [end_triangle[0]]])
    return cq.Workplane(obj=cq.Solid.makeLoft([start_wire, end_wire], True))


def _try_line_edge_chamfer_cut_fallback(result_object, targets, amount, feature_id):
    attempts = [
        {{
            "strategy": "line_edge_chamfer_cut_fallback",
            "target_count": len(targets),
        }}
    ]
    if amount <= 0 or not targets:
        return None, attempts
    if any(target["entity"].get("type") != "Line3D" for target in targets):
        attempts.append(
            {{
                "strategy": "line_edge_chamfer_cut_fallback",
                "reason": "non_line_target",
            }}
        )
        return None, attempts

    current = result_object
    initial_volume = _object_volume(current)
    applied = []
    for target_index, target in enumerate(targets):
        edge_spec = target["entity"]
        if edge_spec.get("start_point") is None or edge_spec.get("end_point") is None:
            attempts.append(
                {{
                    "strategy": "line_edge_chamfer_cut_fallback",
                    "target_index": target_index,
                    "reason": "missing_line_endpoints",
                }}
            )
            return None, attempts
        p1 = _tuple3(edge_spec["start_point"])
        p2 = _tuple3(edge_spec["end_point"])
        if _distance3(p1, p2) <= 1e-9:
            attempts.append(
                {{
                    "strategy": "line_edge_chamfer_cut_fallback",
                    "target_index": target_index,
                    "reason": "zero_length_line",
                }}
            )
            return None, attempts
        if abs(p1[2] - p2[2]) > 1e-4:
            attempts.append(
                {{
                    "strategy": "line_edge_chamfer_cut_fallback",
                    "target_index": target_index,
                    "reason": "non_horizontal_line",
                }}
            )
            return None, attempts

        before_volume = _object_volume(current)
        best = None
        edge_length = _distance3(p1, p2)
        max_reasonable_delta = max(edge_length * amount * amount * 8.0, 1e-6)
        min_meaningful_delta = max(edge_length * amount * amount * 0.01, 1e-8)
        for side_index, side in enumerate(_line_chamfer_side_candidates(p1, p2)):
            if best is not None:
                break
            for amount_factor in (1.0, 0.75, 0.5, 0.25):
                used_amount = amount * amount_factor
                try:
                    tool = _line_chamfer_cut_tool(p1, p2, side, used_amount)
                    candidate = current.cut(tool)
                    candidate = _repair_invalid_object(candidate, operation_type="line_chamfer_cut")
                    after_volume = _object_volume(candidate)
                    volume_delta = before_volume - after_volume
                    if (
                        _object_is_valid(candidate)
                        and after_volume > 0
                        and volume_delta > 1e-8
                        and volume_delta <= max_reasonable_delta
                    ):
                        if volume_delta >= min_meaningful_delta:
                            best = {{
                                "candidate": candidate,
                                "side_index": side_index,
                                "amount": used_amount,
                                "amount_factor": amount_factor,
                                "before_volume": before_volume,
                                "after_volume": after_volume,
                                "volume_delta": volume_delta,
                            }}
                            break
                except Exception as exc:
                    if len(attempts) < 8:
                        attempts.append(
                            {{
                                "strategy": "line_edge_chamfer_cut_fallback",
                                "target_index": target_index,
                                "side_index": side_index,
                                "amount_factor": amount_factor,
                                "message": str(exc),
                            }}
                        )
        if best is None:
            attempts.append(
                {{
                    "strategy": "line_edge_chamfer_cut_fallback",
                    "target_index": target_index,
                    "reason": "no_valid_volume_reducing_cut",
                }}
            )
            return None, attempts
        current = best["candidate"]
        applied.append(
            {{
                "target_index": target_index,
                "side_index": best["side_index"],
                "amount": best["amount"],
                "amount_factor": best["amount_factor"],
                "before_volume": best["before_volume"],
                "after_volume": best["after_volume"],
                "volume_delta": best["volume_delta"],
            }}
        )

    final_volume = _object_volume(current)
    if not _object_is_valid(current) or final_volume <= 0 or final_volume >= initial_volume:
        attempts.append(
            {{
                "strategy": "line_edge_chamfer_cut_fallback",
                "reason": "final_candidate_not_volume_reducing",
                "before_volume": initial_volume,
                "after_volume": final_volume,
            }}
        )
        return None, attempts
    FUTURECAD_REPAIRS.append(
        {{
            "feature": feature_id,
            "type": "chamfer",
            "repair": "line_edge_chamfer_cut_fallback",
            "requested_amount": amount,
            "target_count": len(targets),
            "applied_count": len(applied),
            "before_volume": initial_volume,
            "after_volume": final_volume,
            "volume_delta": initial_volume - final_volume,
            "applied": applied,
        }}
    )
    return current, attempts


def _try_stepwise_edge_operation(result_object, targets, amount, operation_type, feature_id):
    current = result_object
    attempts = [
        {{
            "strategy": "stepwise_edge_operation",
            "target_count": len(targets),
        }}
    ]
    applied = []
    for target_index, target in enumerate(targets):
        ranked = _ranked_edge_candidates(current, [target], max_candidates=12)
        if not ranked or not ranked[0]:
            attempts.append(
                {{
                    "strategy": "stepwise_edge_operation",
                    "target_index": target_index,
                    "message": "no edge candidates",
                    "applied_count": len(applied),
                }}
            )
            return None, attempts
        target_attempts = []
        matched = False
        for score, edge_index, edge in ranked[0]:
            for amount_factor in (1.0, 0.75, 0.5, 0.25):
                used_amount = amount * amount_factor
                try:
                    candidate = _run_edge_operation(current, [edge], used_amount, operation_type)
                    candidate = _repair_invalid_object(candidate, operation_type=operation_type)
                    if _object_is_valid(candidate) and _object_volume(candidate) > 0:
                        current = candidate
                        applied.append(
                            {{
                                "target_index": target_index,
                                "edge_index": edge_index,
                                "score": score,
                                "amount": used_amount,
                                "amount_factor": amount_factor,
                            }}
                        )
                        matched = True
                        break
                    if len(target_attempts) < 4:
                        target_attempts.append(
                            {{
                                "edge_index": edge_index,
                                "score": score,
                                "amount": used_amount,
                                "amount_factor": amount_factor,
                                "valid": _object_is_valid(candidate),
                            }}
                        )
                except Exception as exc:
                    if len(target_attempts) < 4:
                        target_attempts.append(
                            {{
                                "edge_index": edge_index,
                                "score": score,
                                "amount": used_amount,
                                "amount_factor": amount_factor,
                                "message": str(exc),
                            }}
                        )
            if matched:
                break
        if not matched:
            attempts.append(
                {{
                    "strategy": "stepwise_edge_operation",
                    "target_index": target_index,
                    "message": "no valid single-edge candidate",
                    "applied_count": len(applied),
                    "attempts": target_attempts,
                }}
            )
            return None, attempts
    FUTURECAD_REPAIRS.append(
        {{
            "feature": feature_id,
            "type": operation_type,
            "repair": "stepwise_edge_operation",
            "amount": amount,
            "target_count": len(targets),
            "applied_count": len(applied),
            "applied": applied,
        }}
    )
    return current, attempts


def _try_edge_operation(result_object, targets, amount, operation_type, feature_id=None):
    attempts = []
    if operation_type == "chamfer" and len(targets) > 6 and all(
        target["entity"].get("type") == "Line3D" for target in targets
    ):
        attempts.append(
            {{
                "strategy": "high_target_line_chamfer_fast_path",
                "target_count": len(targets),
            }}
        )
        fallback, fallback_attempts = _try_line_edge_chamfer_cut_fallback(
            result_object,
            targets,
            amount,
            feature_id,
        )
        attempts.extend(fallback_attempts)
        if fallback is not None:
            return fallback, attempts

    ranked = _ranked_edge_candidates(result_object, targets)
    high_confidence_best = bool(ranked) and all(
        entries and entries[0][0] <= 1e-6 for entries in ranked
    )
    selected = result_object.edges(_FutureCadEdgeSelector(targets)).vals()
    if selected:
        try:
            candidate = _run_edge_operation(result_object, selected, amount, operation_type)
            candidate = _repair_invalid_object(candidate, operation_type=operation_type)
            if _object_is_valid(candidate) and _object_volume(candidate) > 0:
                return candidate, []
            attempts.append({{"strategy": "best_match", "valid": _object_is_valid(candidate)}})
            if high_confidence_best and len(selected) == len(targets):
                attempts.append(
                    {{
                        "strategy": "high_confidence_best_match_failed",
                        "reason": "exact_edge_match_produced_invalid_geometry",
                    }}
                )
                return None, attempts[:12]
        except Exception as exc:
            attempts.append({{"strategy": "best_match", "message": str(exc)}})

    if len(targets) > 6:
        attempts.append(
            {{
                "strategy": "ranked_combination_skipped",
                "reason": "too_many_edge_targets",
                "target_count": len(targets),
            }}
        )
        if operation_type == "chamfer" and all(
            target["entity"].get("type") == "Line3D" for target in targets
        ):
            fallback, fallback_attempts = _try_line_edge_chamfer_cut_fallback(
                result_object,
                targets,
                amount,
                feature_id,
            )
            attempts.extend(fallback_attempts)
            if fallback is not None:
                return fallback, attempts
        stepwise, stepwise_attempts = _try_stepwise_edge_operation(
            result_object,
            targets,
            amount,
            operation_type,
            feature_id,
        )
        attempts.extend(stepwise_attempts)
        if stepwise is not None:
            return stepwise, attempts
        if operation_type == "chamfer":
            fallback, fallback_attempts = _try_line_edge_chamfer_cut_fallback(
                result_object,
                targets,
                amount,
                feature_id,
            )
            attempts.extend(fallback_attempts)
            if fallback is not None:
                return fallback, attempts
        return None, attempts[:12]

    combinations = []
    for combination in itertools.product(*ranked):
        edge_indices = [edge_index for _score, edge_index, _edge in combination]
        if len(set(edge_indices)) != len(edge_indices):
            continue
        score = sum(score for score, _edge_index, _edge in combination)
        combinations.append((score, edge_indices, [edge for _score, _edge_index, edge in combination]))
    attempt_limit = _edge_combination_attempt_limit(len(targets))
    sorted_combinations = sorted(combinations, key=lambda item: item[0])
    if len(sorted_combinations) > attempt_limit:
        attempts.append(
            {{
                "strategy": "ranked_combination_budget",
                "candidate_count": len(sorted_combinations),
                "attempt_limit": attempt_limit,
            }}
        )
    for score, edge_indices, selected_edges in sorted_combinations[:attempt_limit]:
        try:
            candidate = _run_edge_operation(result_object, selected_edges, amount, operation_type)
            candidate = _repair_invalid_object(candidate, operation_type=operation_type)
            if _object_is_valid(candidate) and _object_volume(candidate) > 0:
                return candidate, attempts
            attempts.append(
                {{
                    "strategy": "ranked_combination",
                    "score": score,
                    "edge_indices": edge_indices,
                    "valid": _object_is_valid(candidate),
                }}
            )
        except Exception as exc:
                if len(attempts) < 8:
                    attempts.append(
                        {{
                            "strategy": "ranked_combination",
                            "score": score,
                        "edge_indices": edge_indices,
                            "message": str(exc),
                        }}
                    )
    stepwise, stepwise_attempts = _try_stepwise_edge_operation(
        result_object,
        targets,
        amount,
        operation_type,
        feature_id,
    )
    attempts.extend(stepwise_attempts)
    if stepwise is not None:
        return stepwise, attempts
    if operation_type == "chamfer":
        fallback, fallback_attempts = _try_line_edge_chamfer_cut_fallback(
            result_object,
            targets,
            amount,
            feature_id,
        )
        attempts.extend(fallback_attempts)
        if fallback is not None:
            return fallback, attempts
    return None, attempts[:12]


def _dedupe_shapes(shapes):
    deduped = []
    seen = set()
    for shape in shapes:
        key = id(shape.wrapped) if hasattr(shape, "wrapped") else id(shape)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(shape)
    return deduped


def _try_face_edge_operation(result_object, targets, amount, operation_type, feature_id=None):
    attempts = []
    try:
        selected_faces = result_object.faces(_FutureCadFaceSelector(targets)).vals()
        selected_edges = _dedupe_shapes(
            result_object.faces(_FutureCadFixedFaceSelector(selected_faces)).edges().vals()
        )
    except Exception as exc:
        return None, [
            {{
                "strategy": "face_boundary_edges",
                "message": str(exc),
            }}
        ]
    if not selected_edges:
        return None, [{{"strategy": "face_boundary_edges", "reason": "no_edges"}}]
    try:
        candidate = _run_edge_operation(result_object, selected_edges, amount, operation_type)
        candidate = _repair_invalid_object(candidate, operation_type=operation_type)
        if _object_is_valid(candidate) and _object_volume(candidate) > 0:
            return candidate, attempts
        attempts.append(
            {{
                "strategy": "face_boundary_edges",
                "edge_count": len(selected_edges),
                "valid": _object_is_valid(candidate),
            }}
        )
    except Exception as exc:
        attempts.append(
            {{
                "strategy": "face_boundary_edges",
                "edge_count": len(selected_edges),
                "message": str(exc),
            }}
        )

    current = result_object
    applied = []
    for index, edge in enumerate(selected_edges[:32]):
        try:
            candidate = _run_edge_operation(current, [edge], amount, operation_type)
            candidate = _repair_invalid_object(candidate, operation_type=operation_type)
            if _object_is_valid(candidate) and _object_volume(candidate) > 0:
                current = candidate
                applied.append(index)
                continue
            if len(attempts) < 12:
                attempts.append(
                    {{
                        "strategy": "stepwise_face_boundary_edge",
                        "edge_index": index,
                        "valid": _object_is_valid(candidate),
                    }}
                )
        except Exception as exc:
            if len(attempts) < 12:
                attempts.append(
                    {{
                        "strategy": "stepwise_face_boundary_edge",
                        "edge_index": index,
                        "message": str(exc),
                    }}
                )
    if applied:
        FUTURECAD_REPAIRS.append(
            {{
                "feature": feature_id,
                "type": operation_type,
                "repair": "stepwise_face_edge_operation",
                "amount": amount,
                "face_target_count": len(targets),
                "candidate_edge_count": len(selected_edges),
                "applied_count": len(applied),
                "applied_edge_indices": applied,
            }}
        )
        return current, attempts
    return None, attempts[:12]


def _face_normal(face):
    try:
        return _vector_tuple(face.normalAt())
    except Exception:
        return None


def _expand_coplanar_faces(all_faces, selected_faces):
    expanded = list(selected_faces)
    wrapped_ids = set(id(face.wrapped) for face in expanded if hasattr(face, "wrapped"))
    for selected in selected_faces:
        selected_normal = _face_normal(selected)
        if selected_normal is None:
            continue
        try:
            selected_center = _vector_tuple(selected.Center())
        except Exception:
            continue
        for face in all_faces:
            if hasattr(face, "wrapped") and id(face.wrapped) in wrapped_ids:
                continue
            normal = _face_normal(face)
            if normal is None or abs(_dot3(normal, selected_normal)) < 0.995:
                continue
            try:
                center = _vector_tuple(face.Center())
            except Exception:
                continue
            plane_offset = abs(_dot3(
                tuple(center[index] - selected_center[index] for index in range(3)),
                selected_normal,
            ))
            if plane_offset <= 1e-4:
                expanded.append(face)
                if hasattr(face, "wrapped"):
                    wrapped_ids.add(id(face.wrapped))
    return expanded


def _run_shell_operation(result_object, selected_faces, thickness, kind, tolerance):
    solid = result_object.findSolid() if hasattr(result_object, "findSolid") else _object_value(result_object)
    shelled = solid.shell(selected_faces, thickness, tolerance=tolerance, kind=kind)
    return cq.Workplane(obj=shelled)


def _try_shell_face_thicken_cut_fallback(result_object, selected_faces, thickness, feature_id=None):
    before_volume = _object_volume(result_object)
    attempts = []
    for candidate_thickness in (-thickness, thickness):
        candidate = result_object
        tool_volumes = []
        try:
            for face in selected_faces:
                tool = face.thicken(candidate_thickness)
                tool_object = cq.Workplane(obj=tool)
                tool_volumes.append(_object_volume(tool_object))
                candidate = candidate.cut(tool_object)
                candidate = _repair_invalid_object(candidate, operation_type="shell_face_thicken_cut")
            after_volume = _object_volume(candidate)
            volume_delta = before_volume - after_volume
            valid = _object_is_valid(candidate) and after_volume > 0 and volume_delta > 1e-7
            attempts.append(
                {{
                    "strategy": "face_thicken_cut_fallback",
                    "thickness": candidate_thickness,
                    "face_count": len(selected_faces),
                    "tool_volumes": tool_volumes,
                    "valid": valid,
                    "before_volume": before_volume,
                    "after_volume": after_volume,
                    "volume_delta": volume_delta,
                }}
            )
            if valid:
                FUTURECAD_REPAIRS.append(
                    {{
                        "feature": feature_id,
                        "type": "shell",
                        "repair": "face_thicken_cut_fallback",
                        "requested_thickness": thickness,
                        "used_thickness": candidate_thickness,
                        "face_count": len(selected_faces),
                        "before_volume": before_volume,
                        "after_volume": after_volume,
                        "volume_delta": volume_delta,
                    }}
                )
                return candidate, attempts
        except Exception as exc:
            attempts.append(
                {{
                    "strategy": "face_thicken_cut_fallback",
                    "thickness": candidate_thickness,
                    "face_count": len(selected_faces),
                    "message": str(exc),
                }}
            )
    return None, attempts


def _face_loop_points(face_spec):
    points = []
    for loop in face_spec.get("loops", []):
        for curve in loop.get("curves", []) or loop.get("loop_curves", []):
            for key in ("start_point", "end_point"):
                if curve.get(key) is not None:
                    points.append(_tuple3(curve[key]))
    unique = []
    for point in points:
        if not any(_distance3(point, existing) <= 1e-7 for existing in unique):
            unique.append(point)
    return unique


def _xy_face_level(face_spec):
    points = _face_loop_points(face_spec)
    if len(points) < 3:
        return None
    zs = [point[2] for point in points]
    if max(zs) - min(zs) > 1e-6:
        return None
    return round(sum(zs) / len(zs), 7)


def _targets_span_multiple_xy_levels(targets):
    levels = [
        level
        for level in (_xy_face_level(target["entity"]) for target in targets)
        if level is not None
    ]
    return len(set(levels)) > 1


def _try_multi_solid_shell_loop_cut_fallback(result_object, targets, thickness, feature_id=None):
    before_volume = _object_volume(result_object)
    candidate = result_object
    attempts = []
    cut_count = 0
    for target in targets:
        face_spec = target["entity"]
        points = _face_loop_points(face_spec)
        if len(points) < 4:
            attempts.append(
                {{
                    "strategy": "multi_solid_shell_loop_cut_fallback",
                    "reason": "insufficient_face_loop_points",
                    "point_count": len(points),
                }}
            )
            continue
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        zs = [point[2] for point in points]
        if max(zs) - min(zs) > 1e-6:
            attempts.append(
                {{
                    "strategy": "multi_solid_shell_loop_cut_fallback",
                    "reason": "non_xy_planar_face_not_supported",
                }}
            )
            continue
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        ztop = sum(zs) / len(zs)
        width = xmax - xmin - 2.0 * thickness
        height = ymax - ymin - 2.0 * thickness
        depth = abs(ztop) - thickness
        if width <= 1e-7 or height <= 1e-7 or depth <= 1e-7:
            attempts.append(
                {{
                    "strategy": "multi_solid_shell_loop_cut_fallback",
                    "reason": "inset_cut_degenerate",
                    "width": width,
                    "height": height,
                    "depth": depth,
                }}
            )
            continue
        tool = (
            cq.Workplane("XY")
            .box(width, height, depth)
            .translate(((xmin + xmax) / 2.0, (ymin + ymax) / 2.0, ztop - depth / 2.0))
        )
        try:
            candidate = candidate.cut(tool)
            candidate = _repair_invalid_object(candidate, operation_type="multi_solid_shell_loop_cut")
            cut_count += 1
            attempts.append(
                {{
                    "strategy": "multi_solid_shell_loop_cut_fallback",
                    "valid": _object_is_valid(candidate),
                    "width": width,
                    "height": height,
                    "depth": depth,
                }}
            )
        except Exception as exc:
            attempts.append(
                {{
                    "strategy": "multi_solid_shell_loop_cut_fallback",
                    "message": str(exc),
                }}
            )
    after_volume = _object_volume(candidate)
    volume_delta = before_volume - after_volume
    if cut_count and _object_is_valid(candidate) and after_volume > 0 and volume_delta > 1e-7:
        FUTURECAD_REPAIRS.append(
            {{
                "feature": feature_id,
                "type": "shell",
                "repair": "multi_solid_shell_loop_cut_fallback",
                "requested_thickness": thickness,
                "cut_count": cut_count,
                "before_volume": before_volume,
                "after_volume": after_volume,
                "volume_delta": volume_delta,
            }}
        )
        return candidate, attempts
    return None, attempts


def _try_shell_operation(result_object, targets, thickness, feature_id=None):
    before_volume = _object_volume(result_object)
    before_bbox = _object_bbox(result_object)
    attempts = []
    solid_count = _object_solid_count(result_object)
    if solid_count > 1 or _targets_span_multiple_xy_levels(targets):
        fallback, fallback_attempts = _try_multi_solid_shell_loop_cut_fallback(
            result_object,
            targets,
            thickness,
            feature_id,
        )
        attempts.extend(fallback_attempts)
        if fallback is not None:
            return fallback, attempts
            attempts.append(
                {{
                    "strategy": "multi_solid_shell_guard",
                    "reason": "native shell skipped because selected faces may span multiple solids or face levels",
                    "solid_count": solid_count,
                    "multi_level_targets": _targets_span_multiple_xy_levels(targets),
                }}
            )
        return None, attempts[:20]
    all_faces = list(result_object.faces().vals())
    selected = result_object.faces(_FutureCadFaceSelector(targets)).vals()
    if selected:
        expanded = _expand_coplanar_faces(all_faces, selected)
        valid_candidates = []
        saw_valid_no_effect_shell = False
        for candidate_thickness in (-thickness, thickness):
            for kind in ("intersection", "arc"):
                try:
                    shelled = _run_shell_operation(result_object, expanded, candidate_thickness, kind, 1e-4)
                    after_volume = _object_volume(shelled)
                    shelled_valid = _object_is_valid(shelled)
                    volume_changed = abs(after_volume - before_volume) > 1e-7
                    if shelled_valid and volume_changed:
                        score = _shell_candidate_score(before_bbox, shelled, candidate_thickness, kind)
                        valid_candidates.append((score, shelled))
                        attempts.append(
                            {{
                                "strategy": "best_match",
                                "thickness": candidate_thickness,
                                "kind": kind,
                                "face_count": len(expanded),
                                "valid": True,
                                "before_volume": before_volume,
                                "after_volume": after_volume,
                                "shell_score": score,
                            }}
                        )
                        if _bbox_delta(before_bbox, _object_bbox(shelled)) <= 1e-6:
                            return shelled, attempts
                        continue
                    if shelled_valid and not volume_changed:
                        saw_valid_no_effect_shell = True
                    attempts.append(
                        {{
                            "strategy": "best_match",
                            "thickness": candidate_thickness,
                            "kind": kind,
                            "face_count": len(expanded),
                            "valid": shelled_valid,
                            "volume_changed": volume_changed,
                            "before_volume": before_volume,
                            "after_volume": after_volume,
                        }}
                    )
                except Exception as exc:
                    attempts.append(
                        {{
                            "strategy": "best_match",
                            "thickness": candidate_thickness,
                            "kind": kind,
                            "face_count": len(expanded),
                            "message": str(exc),
                        }}
                    )
        if valid_candidates:
            return min(valid_candidates, key=lambda item: item[0])[1], attempts
        if saw_valid_no_effect_shell:
            fallback, fallback_attempts = _try_shell_face_thicken_cut_fallback(
                result_object,
                selected,
                thickness,
                feature_id,
            )
            attempts.extend(fallback_attempts)
            if fallback is not None:
                return fallback, attempts
            attempts.append(
                {{
                    "strategy": "best_match_no_effect_guard",
                    "reason": "exact shell face produced no volume change; skipped broad shell fallback",
                }}
            )
            return None, attempts[:20]

    ranked = _ranked_face_candidates(result_object, targets)
    combinations = []
    for combination in itertools.product(*ranked):
        face_indices = [face_index for _score, face_index, _face in combination]
        if len(set(face_indices)) != len(face_indices):
            continue
        score = sum(score for score, _face_index, _face in combination)
        combinations.append((score, face_indices, [face for _score, _face_index, face in combination]))
    for score, face_indices, selected_faces in sorted(combinations, key=lambda item: item[0])[:250]:
        expanded = _expand_coplanar_faces(all_faces, selected_faces)
        for candidate_thickness in (-thickness, thickness):
            for kind in ("intersection", "arc"):
                for tolerance in (1e-4, 1e-3, 1e-2):
                    try:
                        shelled = _run_shell_operation(result_object, expanded, candidate_thickness, kind, tolerance)
                        after_volume = _object_volume(shelled)
                        if _object_is_valid(shelled) and abs(after_volume - before_volume) > 1e-7:
                            return shelled, attempts
                        if len(attempts) < 16:
                            attempts.append(
                                {{
                                    "strategy": "ranked_combination",
                                    "score": score,
                                    "face_indices": face_indices,
                                    "expanded_face_count": len(expanded),
                                    "thickness": candidate_thickness,
                                    "kind": kind,
                                    "tolerance": tolerance,
                                    "valid": _object_is_valid(shelled),
                                    "before_volume": before_volume,
                                    "after_volume": after_volume,
                                }}
                            )
                    except Exception as exc:
                        if len(attempts) < 16:
                            attempts.append(
                                {{
                                    "strategy": "ranked_combination",
                                    "score": score,
                                    "face_indices": face_indices,
                                    "expanded_face_count": len(expanded),
                                    "thickness": candidate_thickness,
                                    "kind": kind,
                                    "tolerance": tolerance,
                                    "message": str(exc),
                                }}
                            )
    return None, attempts[:20]


def _fillet_feature(result_object, feature):
    radius = float((feature.get("parameters") or {{}}).get("radius") or 0.0)
    if radius <= 0:
        FUTURECAD_UNSUPPORTED.append({{"feature": feature.get("id"), "type": "fillet", "reason": "non_positive_radius"}})
        return result_object
    edge_targets = _edge_targets(feature)
    face_targets = _face_targets(feature)
    if edge_targets:
        _record_edge_target_match(result_object, edge_targets, feature.get("id"), "fillet")
        result, attempts = _try_edge_operation(
            result_object,
            edge_targets,
            radius,
            "fillet",
            feature.get("id"),
        )
        if result is not None:
            return result
        FUTURECAD_UNSUPPORTED.append(
            {{
                "feature": feature.get("id"),
                "type": "fillet",
                "reason": "conversion_error",
                "message": "no valid edge-fillet candidate",
                "attempts": attempts,
            }}
        )
        return result_object
    if face_targets:
        _record_face_target_match(result_object, face_targets, feature.get("id"), "fillet")
        result, attempts = _try_face_edge_operation(
            result_object,
            face_targets,
            radius,
            "fillet",
            feature.get("id"),
        )
        if result is not None:
            return result
        FUTURECAD_UNSUPPORTED.append(
            {{
                "feature": feature.get("id"),
                "type": "fillet",
                "reason": "conversion_error",
                "message": "no valid face-boundary fillet candidate",
                "attempts": attempts,
            }}
        )
        return result_object
    FUTURECAD_UNSUPPORTED.append({{"feature": feature.get("id"), "type": "fillet", "reason": "no_entities"}})
    return result_object


def _chamfer_feature(result_object, feature):
    width = float((feature.get("parameters") or {{}}).get("width") or 0.0)
    if width <= 0:
        FUTURECAD_UNSUPPORTED.append({{"feature": feature.get("id"), "type": "chamfer", "reason": "non_positive_width"}})
        return result_object
    edge_targets = _edge_targets(feature)
    face_targets = _face_targets(feature)
    if edge_targets:
        _record_edge_target_match(result_object, edge_targets, feature.get("id"), "chamfer")
        result, attempts = _try_edge_operation(
            result_object,
            edge_targets,
            width,
            "chamfer",
            feature.get("id"),
        )
        if result is not None:
            return result
        FUTURECAD_UNSUPPORTED.append(
            {{
                "feature": feature.get("id"),
                "type": "chamfer",
                "reason": "conversion_error",
                "message": "no valid edge-chamfer candidate",
                "attempts": attempts,
            }}
        )
        return result_object
    if face_targets:
        _record_face_target_match(result_object, face_targets, feature.get("id"), "chamfer")
        result, attempts = _try_face_edge_operation(
            result_object,
            face_targets,
            width,
            "chamfer",
            feature.get("id"),
        )
        if result is not None:
            return result
        FUTURECAD_UNSUPPORTED.append(
            {{
                "feature": feature.get("id"),
                "type": "chamfer",
                "reason": "conversion_error",
                "message": "no valid face-boundary chamfer candidate",
                "attempts": attempts,
            }}
        )
        return result_object
    FUTURECAD_UNSUPPORTED.append({{"feature": feature.get("id"), "type": "chamfer", "reason": "no_entities"}})
    return result_object


def _shell_feature(result_object, feature):
    thickness = float((feature.get("parameters") or {{}}).get("thickness") or 0.0)
    if thickness <= 0:
        FUTURECAD_UNSUPPORTED.append({{"feature": feature.get("id"), "type": "shell", "reason": "non_positive_thickness"}})
        return result_object
    face_targets = _face_targets(feature)
    if face_targets:
        _record_face_target_match(result_object, face_targets, feature.get("id"), "shell")
        result, failures = _try_shell_operation(result_object, face_targets, thickness, feature.get("id"))
        if result is not None:
            return result
        FUTURECAD_UNSUPPORTED.append(
            {{
                "feature": feature.get("id"),
                "type": "shell",
                "reason": "conversion_error",
                "message": "no valid non-empty shell result",
                "attempts": failures,
            }}
        )
        return result_object
    FUTURECAD_UNSUPPORTED.append({{"feature": feature.get("id"), "type": "shell", "reason": "no_faces"}})
    return result_object


def _draw_loop(workplane, loop):
    curves = _ordered_curves(loop.get("loop_curves", []))
    if not curves:
        return workplane
    if len(curves) == 1 and curves[0].get("type") == "Circle2D":
        center = _tuple2(curves[0].get("center_point", (0.0, 0.0)))
        return workplane.moveTo(*center).circle(float(curves[0]["radius"]))
    first = curves[0]
    start = _curve_start(first)
    if start is None:
        return workplane
    workplane = workplane.moveTo(*start)
    for curve in curves:
        curve_type = curve.get("type")
        if curve_type == "Line2D":
            workplane = workplane.lineTo(*_tuple2(curve["end_point"]))
        elif curve_type == "Arc2D":
            if "midpoint" in curve:
                workplane = workplane.threePointArc(_tuple2(curve["midpoint"]), _tuple2(curve["end_point"]))
            else:
                workplane = workplane.radiusArc(_tuple2(curve["end_point"]), float(curve["radius"]))
        elif curve_type == "Circle2D":
            center = _tuple2(curve.get("center_point", (0.0, 0.0)))
            workplane = workplane.moveTo(*center).circle(float(curve["radius"]))
        elif curve_type == "BSplineCurve2D":
            points = _ordered_bspline_points(curve)
            if len(points) < 2:
                workplane = workplane.lineTo(*_tuple2(curve["end_point"]))
            else:
                workplane = workplane.spline(
                    points,
                    periodic=bool(curve.get("is_periodic")),
                    includeCurrent=True,
                )
        else:
            FUTURECAD_UNSUPPORTED.append({{"feature": "sketch_loop", "type": curve_type}})
    return workplane.close()


def _draw_sketch(sketch):
    workplane = cq.Workplane(_make_plane(sketch))
    for profile in _sketch_profiles(sketch):
        for loop in profile.get("loops", []):
            workplane = _draw_loop(workplane, loop)
    return workplane


def _sketch_profiles(sketch):
    return list((sketch.get("profiles") or {{}}).values())


def _draw_profile(sketch, profile):
    workplane = cq.Workplane(_make_plane(sketch))
    for loop in profile.get("loops", []):
        workplane = _draw_loop(workplane, loop)
    return workplane


def _ordered_bspline_points(curve):
    points = [_tuple2(point) for point in curve.get("interpolated_points", [])]
    start = _curve_start(curve)
    end = _curve_end(curve)
    if start is not None and end is not None and len(points) >= 2:
        forward = _distance2(points[0], start) + _distance2(points[-1], end)
        reverse = _distance2(points[0], end) + _distance2(points[-1], start)
        if reverse < forward:
            points = list(reversed(points))
    if start is not None and (not points or not _close2(points[0], start)):
        points = [start] + points
    if end is not None and (not points or not _close2(points[-1], end)):
        points = points + [end]
    if start is not None and points and _close2(points[0], start):
        points = points[1:]
    return points


def _apply_depth_two_offset(solid, sketch, depth_two):
    if abs(depth_two) > 1e-9:
        normal = _plane_normal(sketch)
        return solid.translate(tuple(-depth_two * component for component in normal))
    return solid


def _extrude_profile(sketch, profile, total_depth, depth_two):
    solid = _draw_profile(sketch, profile).extrude(total_depth)
    solid = _apply_depth_two_offset(solid, sketch, depth_two)
    return _repair_invalid_object(solid, operation_type="extrude_profile")


def _combine_profile_solids(profile_solids):
    combined = None
    for solid in profile_solids:
        if combined is None:
            combined = solid
            continue
        try:
            candidate = combined.union(solid)
            candidate = _repair_invalid_object(candidate, operation_type="extrude_profile_union")
            if _object_is_valid(candidate) and _object_volume(candidate) > 0:
                combined = candidate
            else:
                combined = combined.add(solid)
                combined = _repair_invalid_object(combined, operation_type="extrude_profile_add")
        except Exception:
            combined = combined.add(solid)
            combined = _repair_invalid_object(combined, operation_type="extrude_profile_add")
    return combined


def _extrude_feature(feature):
    sketch = FUTURECAD_MODEL["features"][feature["sketch_id"]]
    params = feature.get("parameters") or {{}}
    depth_one = float(params.get("depthOne") or 0.0)
    depth_two = float(params.get("depthTwo") or 0.0)
    total_depth = depth_one + depth_two
    if abs(total_depth) <= 1e-9:
        total_depth = depth_one or depth_two or 1e-6
    profiles = _sketch_profiles(sketch)
    if not profiles:
        return _apply_depth_two_offset(_draw_sketch(sketch).extrude(total_depth), sketch, depth_two)
    profile_solids = []
    for profile in profiles:
        try:
            profile_solids.append(_extrude_profile(sketch, profile, total_depth, depth_two))
        except Exception as exc:
            FUTURECAD_UNSUPPORTED.append(
                {{
                    "feature": feature.get("id"),
                    "type": "extrude",
                    "reason": "profile_conversion_error",
                    "message": str(exc),
                }}
            )
    if not profile_solids:
        raise ValueError("No sketch profiles could be extruded.")
    return _combine_profile_solids(profile_solids)


def _revolve_feature(feature):
    sketch = FUTURECAD_MODEL["features"][feature["sketch_id"]]
    params = feature.get("parameters") or {{}}
    axis = params.get("axis") or {{}}
    axis_start = _tuple3(axis.get("point"), (0.0, 0.0, 0.0))
    direction = _tuple3(axis.get("direction"), (0.0, 0.0, 1.0))
    axis_end = tuple(axis_start[index] + direction[index] for index in range(3))
    angle_one = float(params.get("angleOne") or 0.0)
    angle_two = float(params.get("angleTwo") or 0.0)
    revolve_type = (params.get("revolveType") or "ONE_DIRECTION").upper()
    start_angle = 0.0
    if revolve_type == "FULL":
        angle = 360.0
    elif revolve_type == "SYMMETRIC":
        side_two = angle_two if abs(angle_two) > 1e-9 else angle_one
        angle = abs(angle_one) + abs(side_two)
        start_angle = -abs(side_two)
    elif revolve_type == "TWO_DIRECTIONS":
        angle = abs(angle_one) + abs(angle_two)
        start_angle = -abs(angle_two)
    else:
        angle = angle_one if abs(angle_one) > 1e-9 else angle_two
    if abs(angle) <= 1e-9:
        angle = 360.0
        start_angle = 0.0
    if abs(angle) >= 360.0:
        angle = 360.0
        start_angle = 0.0
    plane = _make_plane(sketch)
    local_axis_start = _plane_local_tuple(plane, axis_start)
    local_axis_end = _plane_local_tuple(plane, axis_end)
    revolved = _draw_sketch(sketch).revolve(
        angle,
        axisStart=local_axis_start,
        axisEnd=local_axis_end,
    )
    if abs(start_angle) > 1e-9:
        revolved = revolved.rotate(axis_start, axis_end, start_angle)
    return revolved


def _combine(result_object, tool_object, operation_type):
    op = (operation_type or "NEW").upper()
    tool_object = _repair_invalid_object(tool_object, operation_type="tool")
    if result_object is None or op == "NEW":
        combined = tool_object if result_object is None else result_object.union(tool_object)
        return _repair_invalid_object(combined, operation_type=op)
    if op in {{"ADD", "JOIN", "UNION"}}:
        return _repair_invalid_object(result_object.union(tool_object), operation_type=op)
    if op in {{"REMOVE", "CUT", "SUBTRACT"}}:
        return _repair_invalid_object(result_object.cut(tool_object), operation_type=op)
    if op in {{"INTERSECT", "COMMON"}}:
        return _repair_invalid_object(result_object.intersect(tool_object), operation_type=op)
    FUTURECAD_UNSUPPORTED.append({{"feature": "combine", "operationType": operation_type}})
    return result_object


def build_model():
    result_object = None
    features = FUTURECAD_MODEL.get("features") or {{}}
    for step in FUTURECAD_MODEL.get("sequence") or []:
        feature_type = step.get("type")
        if feature_type == "sketch":
            continue
        feature = features.get(step.get("feature_id"))
        if not isinstance(feature, dict):
            FUTURECAD_UNSUPPORTED.append({{"feature": step.get("feature_id"), "type": feature_type, "reason": "missing_feature"}})
            continue
        params = feature.get("parameters") or {{}}
        try:
            if feature_type == "extrude":
                tool = _extrude_feature(feature)
            elif feature_type == "revolve":
                tool = _revolve_feature(feature)
            elif feature_type == "fillet":
                result_object = _fillet_feature(result_object, feature)
                continue
            elif feature_type == "chamfer":
                result_object = _chamfer_feature(result_object, feature)
                continue
            elif feature_type == "shell":
                result_object = _shell_feature(result_object, feature)
                continue
            else:
                FUTURECAD_UNSUPPORTED.append({{"feature": feature.get("id"), "type": feature_type}})
                continue
            result_object = _combine(result_object, tool, params.get("operationType"))
        except Exception as exc:
            FUTURECAD_UNSUPPORTED.append(
                {{
                    "feature": feature.get("id"),
                    "type": feature_type,
                    "reason": "conversion_error",
                    "message": str(exc),
                }}
            )
    if result_object is None:
        raise ValueError("FutureCAD conversion produced no CadQuery solid.")
    return result_object


result = build_model()
'''
