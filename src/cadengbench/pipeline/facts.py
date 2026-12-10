"""Deterministic geometry, topology, history, and grounding extraction."""

from __future__ import annotations

import ast
from collections import Counter
import math
from pathlib import Path
from typing import Any

from cadengbench.cadquery_ast import parse_cadquery_ast, walk_cadquery_ast
from cadengbench.fusion360 import analyze_history_support
from .config import ItemConfig, PipelineConfig
from .io import read_json, relative_posix, sha256_file, sha256_json, write_json
from .item import available, artifact_pointer, load_item, save_item


FACT_PACKET_VERSION = "cadengbench-p.fact-packet.v1"
ROUND_DIGITS = 7
FUSION_LENGTH_SCALE_TO_MM = 10.0
FUSION_FACE_LINEAGE_VERSION = "fusion_source_face_lineage_v1"

FUSION_SURFACE_TYPES = {
    "PlaneSurfaceType": "PLANE",
    "CylinderSurfaceType": "CYLINDER",
    "ConeSurfaceType": "CONE",
    "SphereSurfaceType": "SPHERE",
    "TorusSurfaceType": "TORUS",
    "NurbsSurfaceType": "BSPLINE",
}

FUSION_PRODUCED_FACE_FIELDS = {
    "ExtrudeFeature": "extrude_faces",
}


def rounded(value: float) -> float:
    return round(float(value), ROUND_DIGITS)


def vector(value: Any) -> list[float]:
    return [rounded(value.x), rounded(value.y), rounded(value.z)]


def bbox_record(shape: Any) -> dict[str, float]:
    bbox = shape.BoundingBox()
    return {
        "xmin": rounded(bbox.xmin),
        "ymin": rounded(bbox.ymin),
        "zmin": rounded(bbox.zmin),
        "xmax": rounded(bbox.xmax),
        "ymax": rounded(bbox.ymax),
        "zmax": rounded(bbox.zmax),
        "xlen": rounded(bbox.xlen),
        "ylen": rounded(bbox.ylen),
        "zlen": rounded(bbox.zlen),
        "diagonal": rounded(math.sqrt(bbox.xlen**2 + bbox.ylen**2 + bbox.zlen**2)),
    }


def _solid_set_mass_properties(shape: Any) -> dict[str, Any]:
    """Return mass properties without trusting aggregate Compound methods.

    STEP importers commonly wrap one or more valid solids in a CadQuery
    Compound. Some legal wrapper layouts raise ``StopIteration`` from
    ``Compound.Volume()``, ``Area()``, or ``Center()`` even though every
    constituent solid is valid. Summing solid mass properties is also the
    correct definition for disconnected multi-body source artifacts.
    """
    solids = list(shape.Solids())
    if not solids:
        raise ValueError("geometry contains no solids")

    volume = 0.0
    surface_area = 0.0
    weighted_center = [0.0, 0.0, 0.0]
    for solid in solids:
        if not bool(solid.isValid()):
            raise ValueError("geometry contains an invalid solid")
        solid_volume = abs(float(solid.Volume()))
        solid_area = float(solid.Area())
        center = solid.Center()
        center_values = [float(center.x), float(center.y), float(center.z)]
        if (
            not math.isfinite(solid_volume)
            or solid_volume <= 0.0
            or not math.isfinite(solid_area)
            or solid_area <= 0.0
            or not all(math.isfinite(value) for value in center_values)
        ):
            raise ValueError("geometry has non-finite or non-positive mass properties")
        volume += solid_volume
        surface_area += solid_area
        for axis, value in enumerate(center_values):
            weighted_center[axis] += solid_volume * value

    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError("geometry has non-positive total volume")
    return {
        "solids": solids,
        "volume": volume,
        "surface_area": surface_area,
        "center": [value / volume for value in weighted_center],
    }


def _geom_type(entity: Any) -> str:
    try:
        return str(entity.geomType()).upper()
    except Exception:
        return "UNKNOWN"


def _face_signature(face: Any) -> dict[str, Any]:
    signature: dict[str, Any] = {
        "geometry_type": _geom_type(face),
        "area": rounded(face.Area()),
        "center": vector(face.Center()),
        "bbox": bbox_record(face),
    }
    try:
        normal = face.normalAt()
        signature["normal_at_center"] = vector(normal)
    except Exception:
        signature["normal_at_center"] = None
    try:
        u_min, u_max, v_min, v_max = face.uvBounds()
        signature["uv_bounds"] = [
            rounded(value) for value in (u_min, u_max, v_min, v_max)
        ]
    except Exception:
        signature["uv_bounds"] = None
    if signature["geometry_type"] == "CYLINDER":
        try:
            cylinder = face._geomAdaptor().Cylinder()
            axis = cylinder.Axis()
            signature["surface_parameters"] = {
                "radius": rounded(cylinder.Radius()),
                "axis_location": [
                    rounded(axis.Location().X()),
                    rounded(axis.Location().Y()),
                    rounded(axis.Location().Z()),
                ],
                "axis_direction": [
                    rounded(axis.Direction().X()),
                    rounded(axis.Direction().Y()),
                    rounded(axis.Direction().Z()),
                ],
            }
        except Exception:
            signature["surface_parameters"] = None
    return signature


def _edge_signature(edge: Any) -> dict[str, Any]:
    vertices = sorted((vector(vertex.Center()) for vertex in edge.Vertices()))
    signature: dict[str, Any] = {
        "geometry_type": _geom_type(edge),
        "length": rounded(edge.Length()),
        "center": vector(edge.Center()),
        "bbox": bbox_record(edge),
        "vertices": vertices,
    }
    if signature["geometry_type"] == "CIRCLE":
        try:
            radius = edge.radius()
            signature["radius"] = rounded(radius)
        except Exception:
            signature["radius"] = None
    return signature


def _stable_entities(
    entities: list[Any], kind: str
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    descriptors = []
    for raw_index, entity in enumerate(entities):
        signature = (
            _face_signature(entity) if kind == "face" else _edge_signature(entity)
        )
        descriptors.append(
            {
                "raw_occt_index": raw_index,
                "signature": signature,
                "signature_hash": sha256_json(signature),
            }
        )
    descriptors.sort(
        key=lambda value: (value["signature_hash"], value["raw_occt_index"])
    )
    counts: Counter[str] = Counter()
    raw_to_stable: dict[int, str] = {}
    for descriptor in descriptors:
        short_hash = descriptor["signature_hash"][:12]
        counts[short_hash] += 1
        suffix = "" if counts[short_hash] == 1 else f"_{counts[short_hash]}"
        descriptor["entity_id"] = f"{kind}_{short_hash}{suffix}"
        raw_to_stable[descriptor["raw_occt_index"]] = descriptor["entity_id"]
    descriptors.sort(key=lambda value: value["entity_id"])
    return descriptors, raw_to_stable


def _point_values(value: Any) -> tuple[float, float, float] | None:
    if not isinstance(value, dict):
        return None
    coordinates = tuple(value.get(axis) for axis in ("x", "y", "z"))
    if not all(
        isinstance(coordinate, (int, float)) and not isinstance(coordinate, bool)
        for coordinate in coordinates
    ):
        return None
    return tuple(float(coordinate) for coordinate in coordinates)


def _bbox_contains_point(
    bbox: dict[str, Any], point: tuple[float, float, float], tolerance: float
) -> bool:
    return all(
        float(bbox[lower]) - tolerance <= coordinate <= float(bbox[upper]) + tolerance
        for coordinate, lower, upper in zip(
            point,
            ("xmin", "ymin", "zmin"),
            ("xmax", "ymax", "zmax"),
        )
    )


def _fusion_produced_face_ids(entity: dict[str, Any]) -> list[str]:
    field = FUSION_PRODUCED_FACE_FIELDS.get(str(entity.get("type")))
    values = entity.get(field) if field else None
    if not isinstance(values, list):
        return []
    return sorted({value for value in values if isinstance(value, str)})


def _fusion_final_face_state(payload: dict[str, Any]) -> dict[str, Any] | None:
    entities = payload.get("entities") or {}
    final_state = None
    for position, timeline_record in enumerate(payload.get("timeline") or []):
        entity_id = timeline_record.get("entity")
        entity = entities.get(entity_id) or {}
        face_descriptors = entity.get("faces") or {}
        if not isinstance(face_descriptors, dict) or not face_descriptors:
            continue
        body_face_ids = {
            face_id
            for body in (entity.get("bodies") or {}).values()
            if isinstance(body, dict)
            for face_id in body.get("faces") or []
            if isinstance(face_id, str)
        }
        if not body_face_ids:
            body_face_ids = set(face_descriptors)
        final_state = {
            "entity_id": entity_id,
            "operation_id": f"fusion:{entity_id}",
            "operation_pointer": f"/timeline/{position}",
            "face_descriptors": face_descriptors,
            "face_ids": sorted(body_face_ids),
        }
    return final_state


def _fusion_candidate_evidence(
    point_mm: tuple[float, float, float],
    mapped_geometry_type: str,
    canonical_faces: list[Any],
    face_records_by_raw_index: dict[int, dict[str, Any]],
    bbox_tolerance_mm: float,
    surface_tolerance_mm: float,
) -> list[dict[str, Any]]:
    import cadquery as cq

    point_vertex = cq.Vertex.makeVertex(*point_mm)
    candidates = []
    for raw_index, face in enumerate(canonical_faces):
        record = face_records_by_raw_index[raw_index]
        signature = record["signature"]
        if signature["geometry_type"] != mapped_geometry_type:
            continue
        bbox_contains_point = _bbox_contains_point(
            signature["bbox"], point_mm, bbox_tolerance_mm
        )
        try:
            surface_distance = float(face.distance(point_vertex))
        except Exception:
            surface_distance = math.inf
        center_distance = math.dist(
            point_mm, tuple(float(value) for value in signature["center"])
        )
        candidates.append(
            {
                "canonical_face_id": record["entity_id"],
                "canonical_face_signature_hash": record["signature_hash"],
                "geometry_type": signature["geometry_type"],
                "bbox_contains_point": bbox_contains_point,
                "surface_distance_mm": rounded(surface_distance)
                if math.isfinite(surface_distance)
                else None,
                "center_distance_mm": rounded(center_distance),
                "eligible": bool(
                    bbox_contains_point
                    and math.isfinite(surface_distance)
                    and surface_distance <= surface_tolerance_mm
                ),
                "_surface_distance": surface_distance,
                "_center_distance": center_distance,
            }
        )
    candidates.sort(
        key=lambda candidate: (
            not candidate["eligible"],
            candidate["_surface_distance"],
            candidate["_center_distance"],
            candidate["canonical_face_id"],
        )
    )
    return candidates


def _fusion_lineage_evidence(
    *,
    source_operation_id: str,
    source_operation_pointer: str,
    source_entity_id: str,
    source_face_id: str,
    source_descriptor: Any,
    final_state: dict[str, Any] | None,
    canonical_faces: list[Any],
    face_records_by_raw_index: dict[int, dict[str, Any]],
    bbox_tolerance_mm: float,
    surface_tolerance_mm: float,
    comparison_tolerance_mm: float,
) -> dict[str, Any]:
    source_face_pointer = f"/entities/{source_entity_id}/faces/{source_face_id}"
    evidence: dict[str, Any] = {
        "method": FUSION_FACE_LINEAGE_VERSION,
        "status": "unresolved",
        "source_operation_id": source_operation_id,
        "source_operation_pointer": source_operation_pointer,
        "source_face_id": source_face_id,
        "source_face_pointer": source_face_pointer,
        "match_descriptor_pointer": None,
        "source_face_index": (
            source_descriptor.get("index")
            if isinstance(source_descriptor, dict)
            else None
        ),
        "source_surface_type": (
            source_descriptor.get("surface_type")
            if isinstance(source_descriptor, dict)
            else None
        ),
        "source_operation_point_on_face_cm": None,
        "match_descriptor_index": None,
        "match_descriptor_surface_type": None,
        "mapped_geometry_type": None,
        "point_on_face_source_cm": None,
        "point_on_face_canonical_mm": None,
        "source_face_survives_final_body": False,
        "canonical_face_id": None,
        "canonical_face_signature_hash": None,
        "bbox_tolerance_mm": rounded(bbox_tolerance_mm),
        "surface_tolerance_mm": rounded(surface_tolerance_mm),
        "eligible_candidate_count": 0,
        "candidate_evidence": [],
        "reason": None,
    }
    if not isinstance(source_descriptor, dict):
        evidence["status"] = "unresolved_source_face_descriptor_missing"
        evidence["reason"] = (
            "Produced source face ID has no descriptor on its source operation."
        )
        return evidence
    source_point_cm = _point_values(source_descriptor.get("point_on_face"))
    if source_point_cm is not None:
        evidence["source_operation_point_on_face_cm"] = [
            rounded(value) for value in source_point_cm
        ]
    if final_state is None:
        evidence["status"] = "unresolved_final_source_body_missing"
        evidence["reason"] = (
            "No final Fusion operation exposes source face descriptors."
        )
        return evidence
    final_face_ids = set(final_state["face_ids"])
    if source_face_id not in final_face_ids:
        evidence["status"] = "unresolved_source_face_not_in_final_body"
        evidence["reason"] = (
            "The produced source face ID does not survive in the final Fusion body."
        )
        return evidence
    evidence["source_face_survives_final_body"] = True
    final_descriptor = final_state["face_descriptors"].get(source_face_id)
    if not isinstance(final_descriptor, dict):
        evidence["status"] = "unresolved_final_source_face_descriptor_missing"
        evidence["reason"] = (
            "The final Fusion body references the face ID without a descriptor."
        )
        return evidence
    evidence["match_descriptor_pointer"] = (
        f"/entities/{final_state['entity_id']}/faces/{source_face_id}"
    )
    evidence["match_descriptor_index"] = final_descriptor.get("index")
    evidence["match_descriptor_surface_type"] = final_descriptor.get("surface_type")
    mapped_geometry_type = FUSION_SURFACE_TYPES.get(
        str(final_descriptor.get("surface_type"))
    )
    evidence["mapped_geometry_type"] = mapped_geometry_type
    if mapped_geometry_type is None:
        evidence["status"] = "unresolved_source_surface_type"
        evidence["reason"] = (
            "The Fusion surface type has no conservative canonical mapping."
        )
        return evidence
    final_point_cm = _point_values(final_descriptor.get("point_on_face"))
    if final_point_cm is None:
        evidence["status"] = "unresolved_point_on_face_missing"
        evidence["reason"] = (
            "The final source face descriptor has no numeric point_on_face."
        )
        return evidence
    point_mm = tuple(value * FUSION_LENGTH_SCALE_TO_MM for value in final_point_cm)
    evidence["point_on_face_source_cm"] = [rounded(value) for value in final_point_cm]
    evidence["point_on_face_canonical_mm"] = [rounded(value) for value in point_mm]
    candidates = _fusion_candidate_evidence(
        point_mm,
        mapped_geometry_type,
        canonical_faces,
        face_records_by_raw_index,
        bbox_tolerance_mm,
        surface_tolerance_mm,
    )
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    evidence["eligible_candidate_count"] = len(eligible)
    evidence["candidate_evidence"] = [
        {key: value for key, value in candidate.items() if not key.startswith("_")}
        for candidate in candidates[:3]
    ]
    if not eligible:
        evidence["status"] = "unresolved_no_canonical_face_candidate"
        evidence["reason"] = (
            "No same-type canonical face both contains the converted source point and lies within "
            "the surface-distance tolerance."
        )
        return evidence
    best = eligible[0]
    if len(eligible) > 1:
        second = eligible[1]
        surface_separated = (
            second["_surface_distance"] - best["_surface_distance"]
            > comparison_tolerance_mm
        )
        center_separated = (
            abs(second["_surface_distance"] - best["_surface_distance"])
            <= comparison_tolerance_mm
            and second["_center_distance"] - best["_center_distance"]
            > bbox_tolerance_mm
        )
        if not surface_separated and not center_separated:
            evidence["status"] = "unresolved_ambiguous_canonical_face_candidates"
            evidence["reason"] = (
                "Multiple canonical faces have indistinguishable surface and center evidence."
            )
            return evidence
    evidence.update(
        {
            "status": "matched_unambiguous",
            "canonical_face_id": best["canonical_face_id"],
            "canonical_face_signature_hash": best["canonical_face_signature_hash"],
            "bbox_contains_point": best["bbox_contains_point"],
            "surface_distance_mm": best["surface_distance_mm"],
            "center_distance_mm": best["center_distance_mm"],
            "reason": None,
        }
    )
    return evidence


def _fusion_operation_geometry_signature(
    evidence_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    canonical_faces = sorted(
        (
            {
                "source_face_id": evidence["source_face_id"],
                "canonical_face_id": evidence["canonical_face_id"],
                "canonical_face_signature_hash": evidence[
                    "canonical_face_signature_hash"
                ],
            }
            for evidence in evidence_records
            if evidence["status"] == "matched_unambiguous"
        ),
        key=lambda value: (value["source_face_id"], value["canonical_face_id"]),
    )
    if not canonical_faces:
        return None
    signature = {
        "signature_version": FUSION_FACE_LINEAGE_VERSION,
        "canonical_faces": canonical_faces,
    }
    signature["aggregate_signature_hash"] = sha256_json(signature)
    return signature


def _fusion_face_lineage(
    payload: dict[str, Any],
    history: dict[str, Any],
    canonical_faces: list[Any],
    face_records: list[dict[str, Any]],
    raw_face_map: dict[int, str],
) -> dict[str, Any]:
    entities = payload.get("entities") or {}
    final_state = _fusion_final_face_state(payload)
    records_by_id = {record["entity_id"]: record for record in face_records}
    face_records_by_raw_index = {
        raw_index: records_by_id[face_id] for raw_index, face_id in raw_face_map.items()
    }
    canonical_diagonal = max(
        (float(record["signature"]["bbox"]["diagonal"]) for record in face_records),
        default=1.0,
    )
    bbox_tolerance_mm = max(1e-4, canonical_diagonal * 1e-7)
    surface_tolerance_mm = max(1e-5, canonical_diagonal * 1e-8)
    comparison_tolerance_mm = max(1e-7, canonical_diagonal * 1e-10)
    operation_by_id = {
        operation["operation_id"]: operation
        for operation in history["operation_sequence"]
    }
    evidence_by_operation: dict[str, list[dict[str, Any]]] = {}
    for position, timeline_record in enumerate(payload.get("timeline") or []):
        source_entity_id = timeline_record.get("entity")
        entity = entities.get(source_entity_id) or {}
        produced_face_ids = _fusion_produced_face_ids(entity)
        if not produced_face_ids:
            continue
        source_operation_id = f"fusion:{source_entity_id}"
        operation = operation_by_id.get(source_operation_id)
        source_operation_pointer = (
            operation["source_pointer"]
            if operation is not None
            else f"/timeline/{position}"
        )
        source_descriptors = entity.get("faces") or {}
        evidence_by_operation[source_operation_id] = [
            _fusion_lineage_evidence(
                source_operation_id=source_operation_id,
                source_operation_pointer=source_operation_pointer,
                source_entity_id=source_entity_id,
                source_face_id=source_face_id,
                source_descriptor=source_descriptors.get(source_face_id),
                final_state=final_state,
                canonical_faces=canonical_faces,
                face_records_by_raw_index=face_records_by_raw_index,
                bbox_tolerance_mm=bbox_tolerance_mm,
                surface_tolerance_mm=surface_tolerance_mm,
                comparison_tolerance_mm=comparison_tolerance_mm,
            )
            for source_face_id in produced_face_ids
        ]

    claims_by_canonical_face: dict[str, list[dict[str, Any]]] = {}
    for evidence_records in evidence_by_operation.values():
        for evidence in evidence_records:
            if evidence["status"] == "matched_unambiguous":
                claims_by_canonical_face.setdefault(
                    evidence["canonical_face_id"], []
                ).append(evidence)
    for canonical_face_id, claims in claims_by_canonical_face.items():
        if len(claims) <= 1:
            continue
        source_face_ids = sorted(claim["source_face_id"] for claim in claims)
        for claim in claims:
            claim["status"] = "unresolved_canonical_face_collision"
            claim["proposed_canonical_face_id"] = canonical_face_id
            claim["canonical_face_id"] = None
            claim["canonical_face_signature_hash"] = None
            claim["reason"] = (
                "Multiple Fusion source faces selected the same canonical face: "
                + ", ".join(source_face_ids)
            )

    operation_mappings = []
    for operation in history["operation_sequence"]:
        evidence_records = evidence_by_operation.get(operation["operation_id"])
        if evidence_records is None:
            continue
        matched = [
            evidence
            for evidence in evidence_records
            if evidence["status"] == "matched_unambiguous"
        ]
        if matched and len(matched) == len(evidence_records):
            evidence_status = "S0_D1_source_face_lineage_unambiguous"
        elif matched:
            evidence_status = "S0_D1_partial_source_face_lineage"
        else:
            evidence_status = "source_operation_face_lineage_unresolved"
        operation_mappings.append(
            {
                "feature_id": operation["operation_id"],
                "source_operation_refs": [operation["source_pointer"]],
                "source_face_ids": sorted(
                    evidence["source_face_id"] for evidence in evidence_records
                ),
                "face_ids": sorted(
                    evidence["canonical_face_id"] for evidence in matched
                ),
                "edge_ids": [],
                "geometry_signature": _fusion_operation_geometry_signature(
                    evidence_records
                ),
                "lineage_evidence": sorted(
                    evidence_records, key=lambda evidence: evidence["source_face_id"]
                ),
                "evidence_status": evidence_status,
            }
        )

    all_evidence = [
        evidence
        for mapping in operation_mappings
        for evidence in mapping["lineage_evidence"]
    ]
    matched_evidence = [
        evidence
        for evidence in all_evidence
        if evidence["status"] == "matched_unambiguous"
    ]
    surviving_evidence = [
        evidence
        for evidence in all_evidence
        if evidence["source_face_survives_final_body"]
    ]
    mapped_canonical_face_ids = {
        evidence["canonical_face_id"] for evidence in matched_evidence
    }

    def coverage(numerator: int, denominator: int) -> float | None:
        return rounded(numerator / denominator) if denominator else None

    final_source_face_ids = final_state["face_ids"] if final_state is not None else []
    return {
        "method": FUSION_FACE_LINEAGE_VERSION,
        "source_length_unit": "cm",
        "canonical_length_unit": "mm",
        "source_to_canonical_scale": FUSION_LENGTH_SCALE_TO_MM,
        "matching_policy": {
            "surface_type_map": dict(sorted(FUSION_SURFACE_TYPES.items())),
            "bbox_tolerance_mm": rounded(bbox_tolerance_mm),
            "surface_tolerance_mm": rounded(surface_tolerance_mm),
            "comparison_tolerance_mm": rounded(comparison_tolerance_mm),
            "requires_final_source_face_survival": True,
            "requires_unique_canonical_face_assignment": True,
        },
        "final_source_state": (
            {
                "operation_id": final_state["operation_id"],
                "operation_pointer": final_state["operation_pointer"],
                "source_face_ids": final_source_face_ids,
            }
            if final_state is not None
            else None
        ),
        "operation_mappings": operation_mappings,
        "unresolved_mappings": [
            evidence
            for evidence in all_evidence
            if evidence["status"] != "matched_unambiguous"
        ],
        "coverage": {
            "source_produced_face_count": len(all_evidence),
            "source_surviving_face_count": len(surviving_evidence),
            "source_final_face_count": len(final_source_face_ids),
            "matched_source_face_count": len(matched_evidence),
            "unresolved_source_face_count": len(all_evidence) - len(matched_evidence),
            "canonical_face_count": len(canonical_faces),
            "matched_canonical_face_count": len(mapped_canonical_face_ids),
            "surviving_source_face_coverage": coverage(
                len(matched_evidence), len(surviving_evidence)
            ),
            "final_source_face_coverage": coverage(
                len(matched_evidence), len(final_source_face_ids)
            ),
            "canonical_face_coverage": coverage(
                len(mapped_canonical_face_ids), len(canonical_faces)
            ),
        },
    }


def _unit(values: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(sum(value * value for value in values))
    if length <= 1e-12:
        return (0.0, 0.0, 0.0)
    return tuple(value / length for value in values)


def _dot(
    first: tuple[float, float, float], second: tuple[float, float, float]
) -> float:
    return sum(a * b for a, b in zip(first, second))


def _sub(
    first: tuple[float, float, float], second: tuple[float, float, float]
) -> tuple[float, float, float]:
    return tuple(a - b for a, b in zip(first, second))


def _hole_inventory(faces: list[Any], raw_to_stable: dict[int, str]) -> dict[str, Any]:
    candidates = []
    for raw_index, face in enumerate(faces):
        if _geom_type(face) != "CYLINDER":
            continue
        try:
            cylinder = face._geomAdaptor().Cylinder()
            axis = cylinder.Axis()
            axis_direction = _unit(
                (axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z())
            )
            axis_location = (
                axis.Location().X(),
                axis.Location().Y(),
                axis.Location().Z(),
            )
            u_min, u_max, v_min, v_max = face.uvBounds()
            normal, point = face.normalAt((u_min + u_max) / 2.0, (v_min + v_max) / 2.0)
            point_tuple = (point.x, point.y, point.z)
            normal_tuple = _unit((normal.x, normal.y, normal.z))
            along = _dot(_sub(point_tuple, axis_location), axis_direction)
            axis_point = tuple(
                axis_location[index] + axis_direction[index] * along
                for index in range(3)
            )
            radial = _unit(_sub(point_tuple, axis_point))
            internal = _dot(normal_tuple, radial) < -0.5
            angular_span = abs(float(u_max - u_min))
            projections = [
                _dot(
                    _sub(tuple(vector(vertex.Center())), axis_location), axis_direction
                )
                for vertex in face.Vertices()
            ]
            depth = (
                max(projections) - min(projections)
                if len(projections) >= 2
                else abs(v_max - v_min)
            )
            circular_edges = sum(_geom_type(edge) == "CIRCLE" for edge in face.Edges())
            near_full = angular_span >= 5.5
            is_hole = bool(
                internal and near_full and circular_edges >= 2 and depth > 1e-8
            )
            candidates.append(
                {
                    "feature_id": f"hole_{raw_to_stable[raw_index].split('_', 1)[1]}",
                    "face_id": raw_to_stable[raw_index],
                    "diameter": rounded(2.0 * cylinder.Radius()),
                    "depth": rounded(abs(depth)),
                    "depth_to_diameter": rounded(
                        abs(depth) / (2.0 * cylinder.Radius())
                    ),
                    "axis_direction": [rounded(value) for value in axis_direction],
                    "internal": internal,
                    "near_full_cylinder": near_full,
                    "circular_edge_count": circular_edges,
                    "classification": "hole_candidate"
                    if is_hole
                    else "cylindrical_face_not_hole",
                    "authority": "D1_deterministic_geometry",
                }
            )
        except Exception as exc:
            candidates.append(
                {
                    "face_id": raw_to_stable[raw_index],
                    "classification": "cylinder_measurement_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "authority": "D1_deterministic_geometry",
                }
            )
    holes = [
        candidate
        for candidate in candidates
        if candidate["classification"] == "hole_candidate"
    ]
    return {
        "method": "internal_near_full_cylindrical_face_v1",
        "hole_count": len(holes),
        "holes": holes,
        "all_cylindrical_face_assessments": candidates,
        "limitations": [
            "Blind holes without two circular boundary edges may be missed.",
            "Intersecting or non-cylindrical holes require a later feature recognizer.",
        ],
    }


def replay_geometry_fact_packet(
    step_path: Path,
    *,
    item_id: str,
    variant_id: str,
    authority: str,
) -> dict[str, Any]:
    """Extract the deterministic geometry subset needed to rerun DFM checks.

    This deliberately excludes source-history claims: an edited replay STEP is
    geometry evidence, not a reconstructed native feature tree.
    """
    import cadquery as cq

    shape = cq.importers.importStep(str(step_path)).val()
    mass = _solid_set_mass_properties(shape)
    solids = mass["solids"]
    faces = list(shape.Faces())
    edges = list(shape.Edges())
    face_records, raw_face_map = _stable_entities(faces, "face")
    edge_records, _ = _stable_entities(edges, "edge")
    holes = _hole_inventory(faces, raw_face_map)
    from .manufacturing import wall_thickness_candidates

    return {
        "packet_version": "cadengbench-p.replay-geometry-facts.v1",
        "item_id": item_id,
        "variant_id": variant_id,
        "authority": authority,
        "artifact_hashes": {"replay_step": sha256_file(step_path)},
        "units": {"canonical_length": "mm", "canonical_angle": "degree"},
        "body_count": len(solids),
        "bbox": bbox_record(shape),
        "volume": rounded(mass["volume"]),
        "surface_area": rounded(mass["surface_area"]),
        "center_of_mass_geometry_only": [
            rounded(value) for value in mass["center"]
        ],
        "face_type_counts": dict(
            sorted(Counter(_geom_type(face) for face in faces).items())
        ),
        "edge_type_counts": dict(
            sorted(Counter(_geom_type(edge) for edge in edges).items())
        ),
        "topology_summary": {
            "solid_count": len(solids),
            "shell_count": len(shape.Shells()),
            "face_count": len(faces),
            "edge_count": len(edges),
            "vertex_count": len(shape.Vertices()),
            "is_valid": bool(shape.isValid()),
        },
        "face_table": face_records,
        "edge_table": edge_records,
        "hole_and_cavity_inventory": holes,
        "manufacturing_measurements": {
            "wall_thickness_candidates": wall_thickness_candidates(
                shape, item_id=item_id
            ),
        },
        "extractor_versions": {
            "geometry": "cadquery_occt_solid_set_replay_fact_extractor_v2",
            "entity_ids": "geometric_signature_sha256_v1",
            "hole_inventory": "internal_cylinder_v1",
            "wall_candidates": "parallel_planar_and_coaxial_proxy_v1",
        },
    }


def _call_name(node: ast.Call) -> str:
    function = node.func
    if isinstance(function, ast.Attribute):
        return function.attr
    if isinstance(function, ast.Name):
        return function.id
    return "unknown"


def _number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        child = _number(node.operand)
        return -child if child is not None else None
    return None


def _benchcad_history(path: Path) -> dict[str, Any]:
    source = path.read_text(encoding="utf-8")
    tree = parse_cadquery_ast(source)
    nodes = list(walk_cadquery_ast(tree))
    operations = []
    parameters = []
    relations = []
    for node in nodes:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
            value = _number(node.value)
            if value is not None:
                parameters.append(
                    {
                        "parameter_id": f"python:{name}",
                        "semantic_name": name,
                        "base_value": value,
                        "unit": "unknown",
                        "source_pointer": f"line:{node.lineno}:col:{node.col_offset}",
                        "binding_kind": "python_assignment",
                        "editable": True,
                        "authority": "S0_source_explicit",
                    }
                )
    call_nodes = sorted(
        (node for node in nodes if isinstance(node, ast.Call)),
        key=lambda node: (
            node.end_lineno or node.lineno,
            node.end_col_offset or node.col_offset,
            _call_name(node),
        ),
    )
    operation_occurrences: Counter[tuple[int, str]] = Counter()
    for node in call_nodes:
        call = _call_name(node)
        operation_line = int(node.end_lineno or node.lineno)
        operation_occurrences[(operation_line, call)] += 1
        occurrence = operation_occurrences[(operation_line, call)]
        suffix = "" if occurrence == 1 else f":occurrence_{occurrence}"
        operation_id = f"op:line_{operation_line}:{call}{suffix}"
        operations.append(
            {
                "operation_id": operation_id,
                "operation_type": call,
                "source_pointer": f"line:{operation_line}:col:{node.end_col_offset or node.col_offset}",
                "authority": "S0_source_explicit",
            }
        )
        for index, argument in enumerate(node.args):
            value = _number(argument)
            if value is None:
                continue
            parameters.append(
                {
                    "parameter_id": f"{operation_id}:arg_{index}",
                    "semantic_name": f"{call}.arg_{index}",
                    "base_value": value,
                    "unit": "mm_or_count_needs_semantic_binding",
                    "source_pointer": f"line:{argument.lineno}:col:{argument.col_offset}",
                    "binding_kind": "python_numeric_literal",
                    "editable": call not in {"Vector", "Workplane"},
                    "authority": "S0_source_explicit",
                }
            )
        for keyword in node.keywords:
            value = _number(keyword.value)
            if value is None:
                continue
            parameters.append(
                {
                    "parameter_id": f"{operation_id}:kw_{keyword.arg}",
                    "semantic_name": f"{call}.{keyword.arg}",
                    "base_value": value,
                    "unit": "unknown",
                    "source_pointer": f"line:{keyword.value.lineno}:col:{keyword.value.col_offset}",
                    "binding_kind": "python_keyword_literal",
                    "editable": True,
                    "authority": "S0_source_explicit",
                }
            )
    parameters.sort(key=lambda value: value["parameter_id"])
    for index in range(1, len(operations)):
        relations.append(
            {
                "relation_id": f"sequence:{index - 1}:{index}",
                "relation_type": "precedes",
                "source": operations[index - 1]["operation_id"],
                "target": operations[index]["operation_id"],
                "authority": "S0_source_explicit",
            }
        )
    return {
        "history_kind": "native_cadquery",
        "operation_sequence": operations,
        "operation_graph": {"nodes": operations, "edges": relations},
        "parameter_table": parameters,
        "constraint_relations": [],
        "history_limitations": [
            "Numeric literals are syntactically bound but require semantic unit review.",
            "Commented parameter names are not treated as executable source truth.",
        ],
    }


def _fusion_history(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    entities = payload.get("entities") or {}
    operations = []
    parameters = []
    constraints = []
    edges = []
    timeline = payload.get("timeline") or []
    for position, record in enumerate(timeline):
        entity_id = record.get("entity")
        entity = entities.get(entity_id) or {}
        operation = {
            "operation_id": f"fusion:{entity_id}",
            "operation_type": entity.get("type", "unknown"),
            "name": entity.get("name"),
            "timeline_index": record.get("index"),
            "source_pointer": f"/timeline/{position}",
            "authority": "S0_source_explicit",
        }
        operations.append(operation)
        if position:
            edges.append(
                {
                    "relation_id": f"timeline:{position - 1}:{position}",
                    "relation_type": "precedes",
                    "source": operations[position - 1]["operation_id"],
                    "target": operation["operation_id"],
                    "authority": "S0_source_explicit",
                }
            )
    for entity_id, entity in sorted(entities.items()):
        if not isinstance(entity, dict) or entity.get("type") != "Sketch":
            continue
        for dimension_id, dimension in sorted((entity.get("dimensions") or {}).items()):
            parameter = dimension.get("parameter") or {}
            is_angle = (
                "angular" in str(dimension.get("type", "")).lower()
                or "angle" in str(parameter.get("role", "")).lower()
            )
            source_unit = "radian_source_native" if is_angle else "cm_source_native"
            canonical_value = None
            if isinstance(parameter.get("value"), (int, float)):
                canonical_value = (
                    rounded(math.degrees(float(parameter["value"])))
                    if is_angle
                    else rounded(float(parameter["value"]) * 10.0)
                )
            parameters.append(
                {
                    "parameter_id": f"fusion:{parameter.get('name') or dimension_id}",
                    "semantic_name": parameter.get("role") or dimension.get("type"),
                    "base_value": parameter.get("value"),
                    "unit": source_unit,
                    "canonical_value": canonical_value,
                    "canonical_unit": "degree" if is_angle else "mm",
                    "source_pointer": f"/entities/{entity_id}/dimensions/{dimension_id}/parameter/value",
                    "feature_ref": f"fusion:{entity_id}",
                    "binding_kind": "fusion_driving_dimension",
                    "editable": bool(dimension.get("is_driving")),
                    "authority": "S0_source_explicit",
                }
            )
        for constraint_id, constraint in sorted(
            (entity.get("constraints") or {}).items()
        ):
            constraints.append(
                {
                    "relation_id": f"fusion:{constraint_id}",
                    "relation_type": constraint.get("type", "unknown"),
                    "source_pointer": f"/entities/{entity_id}/constraints/{constraint_id}",
                    "entity_refs": sorted(
                        value
                        for key, value in constraint.items()
                        if key != "type" and isinstance(value, str)
                    ),
                    "hard": True,
                    "z3_encodable": False,
                    "authority": "S0_source_explicit",
                }
            )
    existing_parameter_ids = {parameter["parameter_id"] for parameter in parameters}

    def model_parameters(value: Any, pointer: str) -> list[tuple[str, dict[str, Any]]]:
        records: list[tuple[str, dict[str, Any]]] = []
        if isinstance(value, dict):
            if value.get("type") == "ModelParameter" and value.get("name"):
                records.append((pointer, value))
            for key, child in sorted(value.items()):
                records.extend(model_parameters(child, f"{pointer}/{key}"))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                records.extend(model_parameters(child, f"{pointer}/{index}"))
        return records

    for entity_id, entity in sorted(entities.items()):
        for pointer, parameter in model_parameters(entity, f"/entities/{entity_id}"):
            parameter_id = f"fusion:{parameter['name']}"
            if parameter_id in existing_parameter_ids:
                continue
            role = str(parameter.get("role", ""))
            is_angle = "angle" in role.lower()
            value = parameter.get("value")
            parameters.append(
                {
                    "parameter_id": parameter_id,
                    "semantic_name": role or "ModelParameter",
                    "base_value": value,
                    "unit": "radian_source_native" if is_angle else "cm_source_native",
                    "canonical_value": (
                        rounded(math.degrees(float(value)))
                        if is_angle and isinstance(value, (int, float))
                        else rounded(float(value) * 10.0)
                        if isinstance(value, (int, float))
                        else None
                    ),
                    "canonical_unit": "degree" if is_angle else "mm",
                    "source_pointer": f"{pointer}/value",
                    "feature_ref": f"fusion:{entity_id}",
                    "binding_kind": "fusion_model_parameter",
                    "editable": True,
                    "authority": "S0_source_explicit",
                }
            )
            existing_parameter_ids.add(parameter_id)
    existing_pointers = {
        str(parameter.get("source_pointer")) for parameter in parameters
    }
    support = analyze_history_support(payload)
    for binding in support.get("editable_bindings") or []:
        pointer = str(binding["json_pointer"])
        matching = [
            parameter
            for parameter in parameters
            if str(parameter.get("source_pointer")) == pointer
        ]
        if matching:
            matching[0]["occ_replay_binding_id"] = binding["binding_id"]
            matching[0]["occ_replay_qualified_candidate"] = True
        elif pointer not in existing_pointers:
            parameters.append(
                {
                    "parameter_id": binding["binding_id"],
                    "semantic_name": binding["parameter_role"],
                    "base_value": binding["base_value"],
                    "unit": "cm_source_native",
                    "canonical_value": rounded(
                        float(binding["base_value"])
                        * float(binding["scale_to_canonical"])
                    ),
                    "canonical_unit": binding["canonical_unit"],
                    "source_pointer": pointer,
                    "feature_ref": f"fusion:{binding['feature_id']}",
                    "binding_kind": "fusion_evaluated_profile_occ_replay_parameter",
                    "editable": True,
                    "occ_replay_binding_id": binding["binding_id"],
                    "occ_replay_qualified_candidate": True,
                    "authority": "S0_source_explicit",
                }
            )
            existing_pointers.add(pointer)
        constraints.append(
            {
                "relation_id": f"{binding['binding_id']}:source_to_canonical",
                "relation_type": "exact_unit_conversion",
                "expression": "canonical_value_mm == source_value_cm * 10",
                "source_pointer": pointer,
                "entity_refs": [binding["binding_id"]],
                "hard": True,
                "z3_encodable": True,
                "authority": "D0_deterministic",
            }
        )
        if binding["parameter_role"] in {
            "sketch_circle_radius",
            "sketch_ellipse_major_radius",
            "sketch_ellipse_minor_radius",
        }:
            constraints.append(
                {
                    "relation_id": f"{binding['binding_id']}:diameter",
                    "relation_type": "exact_geometric_identity",
                    "expression": "diameter_mm == 2 * radius_mm",
                    "source_pointer": pointer,
                    "entity_refs": [binding["binding_id"]],
                    "hard": True,
                    "z3_encodable": True,
                    "authority": "D0_deterministic",
                }
            )
    parameters.sort(key=lambda value: value["parameter_id"])
    return {
        "history_kind": "native_fusion360_reconstruction_json",
        "operation_sequence": operations,
        "operation_graph": {"nodes": operations, "edges": edges},
        "parameter_table": parameters,
        "constraint_relations": constraints,
        "source_properties": payload.get("properties") or {},
        "history_limitations": [
            "Fusion source dimensions are stored in centimeters while canonical STEP geometry is millimeters.",
            "No lossless CadQuery replay is asserted.",
        ],
    }


def _walk_numeric(value: Any, pointer: str) -> list[tuple[str, float]]:
    values = []
    if isinstance(value, dict):
        for key, child in sorted(value.items()):
            values.extend(_walk_numeric(child, f"{pointer}/{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            values.extend(_walk_numeric(child, f"{pointer}/{index}"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        values.append((pointer, float(value)))
    return values


def _futurecad_history(path: Path) -> dict[str, Any]:
    from cadengbench.futurecad_to_cadquery import (
        futurecad_source_geometry_summary,
    )

    payload = read_json(path)
    features = payload.get("features") or {}
    operations = []
    parameters = []
    edges = []
    previous_operation = None
    for position, step in enumerate(payload.get("sequence") or []):
        feature_id = step.get("feature_id")
        feature = features.get(feature_id) or {}
        operation_id = f"futurecad:{feature_id}"
        operation = {
            "operation_id": operation_id,
            "operation_type": step.get("type", feature.get("type", "unknown")),
            "name": step.get("name") or feature.get("name"),
            "sequence_index": step.get("index", position),
            "source_pointer": f"/sequence/{position}",
            "authority": "S0_source_explicit",
        }
        operations.append(operation)
        if previous_operation is not None:
            edges.append(
                {
                    "relation_id": f"sequence:{position - 1}:{position}",
                    "relation_type": "precedes",
                    "source": previous_operation,
                    "target": operation_id,
                    "authority": "S0_source_explicit",
                }
            )
        previous_operation = operation_id
        sketch_id = feature.get("sketch_id")
        if sketch_id:
            edges.append(
                {
                    "relation_id": f"sketch_dependency:{feature_id}",
                    "relation_type": "depends_on_sketch",
                    "source": operation_id,
                    "target": f"futurecad:{sketch_id}",
                    "authority": "S0_source_explicit",
                }
            )
        for pointer, numeric_value in _walk_numeric(
            feature.get("parameters") or {}, f"/features/{feature_id}/parameters"
        ):
            leaf = pointer.rsplit("/", 1)[-1]
            parameter_path = pointer.split(f"/features/{feature_id}/parameters/", 1)[-1]
            parameter_key = parameter_path.replace("/", ".")
            nested_parameter = "/" in parameter_path
            parameters.append(
                {
                    "parameter_id": f"futurecad:{feature_id}:{parameter_key}",
                    "semantic_name": f"{operation['operation_type']}.{parameter_key}",
                    "base_value": numeric_value,
                    "unit": (
                        "degree"
                        if "angle" in parameter_key.lower()
                        else "dimensionless"
                        if ".direction." in f".{parameter_key}."
                        else "mm"
                    ),
                    "source_pointer": pointer,
                    "feature_ref": operation_id,
                    "binding_kind": "futurecad_feature_parameter",
                    "editable": (
                        not nested_parameter
                        and (
                            leaf not in {"depthTwo", "angleTwo"} or numeric_value != 0.0
                        )
                    ),
                    "authority": "S0_source_explicit",
                }
            )
    parameters.sort(key=lambda value: value["parameter_id"])
    return {
        "history_kind": "native_futurecad_feature_json",
        "operation_sequence": operations,
        "operation_graph": {"nodes": operations, "edges": edges},
        "parameter_table": parameters,
        "constraint_relations": [],
        "source_geometry_summary": futurecad_source_geometry_summary(payload),
        "history_limitations": [
            "The executable CadQuery artifact is a deterministic conversion proxy, not native FutureCAD truth.",
            "No algebraic relation is asserted unless it exists explicitly in source JSON.",
        ],
    }


def parse_history(item: ItemConfig, history_path: Path) -> dict[str, Any]:
    if item.source_key == "benchcad":
        return _benchcad_history(history_path)
    if item.source_key == "fusion360":
        return _fusion_history(history_path)
    if item.source_key == "futurecad":
        return _futurecad_history(history_path)
    raise ValueError(f"Unsupported source adapter: {item.source_key}")


def _feature_grounding(
    history: dict[str, Any],
    holes: dict[str, Any],
    feature_face_edge_map: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    lineage_by_feature = {
        mapping["feature_id"]: mapping for mapping in (feature_face_edge_map or [])
    }
    features = []
    for operation in history["operation_sequence"]:
        feature = {
            "feature_id": operation["operation_id"],
            "feature_type": operation["operation_type"],
            "source_operation_refs": [operation["source_pointer"]],
            "source_parameter_refs": [
                parameter["parameter_id"]
                for parameter in history["parameter_table"]
                if parameter.get("feature_ref") == operation["operation_id"]
                or parameter["parameter_id"].startswith(operation["operation_id"])
            ],
            "face_ids": [],
            "edge_ids": [],
            "geometry_signature": None,
            "visible_in_views": [],
            "evidence_status": "source_operation_without_brep_lineage",
        }
        lineage = lineage_by_feature.get(operation["operation_id"])
        if lineage is not None:
            feature.update(
                {
                    "face_ids": lineage["face_ids"],
                    "edge_ids": lineage["edge_ids"],
                    "geometry_signature": lineage["geometry_signature"],
                    "lineage_evidence": lineage["lineage_evidence"],
                    "evidence_status": lineage["evidence_status"],
                }
            )
        features.append(feature)
    for hole in holes["holes"]:
        features.append(
            {
                "feature_id": hole["feature_id"],
                "feature_type": "cylindrical_hole_candidate",
                "source_operation_refs": [],
                "source_parameter_refs": [],
                "face_ids": [hole["face_id"]],
                "edge_ids": [],
                "geometry_signature": {
                    "diameter": hole["diameter"],
                    "depth": hole["depth"],
                    "axis_direction": hole["axis_direction"],
                },
                "visible_in_views": [],
                "evidence_status": "D1_deterministic_geometry",
            }
        )
    return {
        "features": features,
        "view_projection_map": {},
        "id_stability_policy": {
            "version": "geometric_signature_sha256_v1",
            "raw_occt_index_scoring_authority": False,
            "signature_fields": [
                "geometry_type",
                "measure",
                "center",
                "bbox",
                "surface_parameters",
            ],
        },
        "conversion_or_edit_aliases": [],
    }


def extract_facts(config: PipelineConfig, item: ItemConfig) -> list[Path]:
    import cadquery as cq

    item_root = config.output_root / "items" / item.item_id
    source_root = item_root / "source"
    step_path = source_root / item.canonical_step
    history_path = source_root / item.native_history
    shape = cq.importers.importStep(str(step_path)).val()
    mass = _solid_set_mass_properties(shape)
    solids = mass["solids"]
    faces = list(shape.Faces())
    edges = list(shape.Edges())
    face_records, raw_face_map = _stable_entities(faces, "face")
    edge_records, _ = _stable_entities(edges, "edge")
    holes = _hole_inventory(faces, raw_face_map)
    history = parse_history(item, history_path)
    feature_face_edge_map: list[dict[str, Any]] = []
    if item.source_key == "fusion360":
        fusion_lineage = _fusion_face_lineage(
            read_json(history_path),
            history,
            faces,
            face_records,
            raw_face_map,
        )
        feature_face_edge_map = fusion_lineage["operation_mappings"]
        history["fusion_face_lineage"] = {
            key: value
            for key, value in fusion_lineage.items()
            if key != "operation_mappings"
        }
    source_text_facts = {}
    source_row_path = source_root / "source_row.json"
    if source_row_path.exists():
        source_row = read_json(source_row_path)
        for key in (
            "record_id",
            "family",
            "standard",
            "category",
            "category_label",
            "edit_type",
            "instruction",
        ):
            if source_row.get(key) is not None:
                source_text_facts[key] = source_row[key]
    fact_packet = {
        "packet_version": FACT_PACKET_VERSION,
        "item_id": item.item_id,
        "artifact_hashes": {
            "canonical_step": sha256_file(step_path),
            "native_history": sha256_file(history_path),
        },
        "units": {"canonical_length": "mm", "canonical_angle": "degree"},
        "body_count": len(solids),
        "bbox": bbox_record(shape),
        "volume": rounded(mass["volume"]),
        "surface_area": rounded(mass["surface_area"]),
        "center_of_mass_geometry_only": [
            rounded(value) for value in mass["center"]
        ],
        "face_type_counts": dict(
            sorted(Counter(_geom_type(face) for face in faces).items())
        ),
        "edge_type_counts": dict(
            sorted(Counter(_geom_type(edge) for edge in edges).items())
        ),
        "topology_summary": {
            "solid_count": len(solids),
            "shell_count": len(shape.Shells()),
            "face_count": len(faces),
            "edge_count": len(edges),
            "vertex_count": len(shape.Vertices()),
            "is_valid": bool(shape.isValid()),
        },
        "face_table": face_records,
        "edge_table": edge_records,
        "raw_face_index_map": {
            str(key): value for key, value in sorted(raw_face_map.items())
        },
        "hole_and_cavity_inventory": holes,
        "manufacturing_feature_candidates": [
            {
                "feature_id": hole["feature_id"],
                "feature_type": "hole",
                "authority": "D1_deterministic_geometry",
                "promotion_status": "geometry_candidate",
            }
            for hole in holes["holes"]
        ],
        "operation_sequence": history["operation_sequence"],
        "operation_graph": history["operation_graph"],
        "parameter_table": history["parameter_table"],
        "constraint_relations": history["constraint_relations"],
        "feature_to_operation_map": [],
        "feature_to_face_edge_map": feature_face_edge_map,
        "source_text_facts": source_text_facts,
        "source_history": {
            key: value
            for key, value in history.items()
            if key
            not in {
                "operation_sequence",
                "operation_graph",
                "parameter_table",
                "constraint_relations",
            }
        },
        "extractor_versions": {
            "geometry": "cadquery_occt_solid_set_fact_extractor_v2",
            "history": (
                f"{item.source_key}_history_adapter_v1+{FUSION_FACE_LINEAGE_VERSION}"
                if item.source_key == "fusion360"
                else f"{item.source_key}_history_adapter_v1"
            ),
            "entity_ids": "geometric_signature_sha256_v1",
            "hole_inventory": "internal_cylinder_v1",
        },
        "validation_results": {
            "step_readable": True,
            "solid_valid": bool(shape.isValid()),
            "nonempty_geometry": bool(faces and edges and mass["volume"] > 0),
            "native_history_parsed": True,
        },
    }
    facts_dir = item_root / "facts" / "v2"
    packet_path = facts_dir / "fact_packet.json"
    grounding_path = facts_dir / "feature_grounding.json"
    grounding = _feature_grounding(history, holes, feature_face_edge_map)
    write_json(packet_path, fact_packet)
    write_json(grounding_path, grounding)
    package = load_item(config, item)
    annotation_package = package["multimodal_annotation_package"]
    annotation_package["deterministic_fact_packet"] = available(
        fact_packet,
        "D1_deterministic_geometry",
        [
            relative_posix(step_path, config.repo_root),
            relative_posix(history_path, config.repo_root),
        ],
    )
    annotation_package["feature_grounding"] = available(
        grounding,
        "D1_deterministic_geometry",
        [relative_posix(packet_path, config.repo_root)],
    )
    annotation_package["deterministic_fact_packet"]["artifact"] = artifact_pointer(
        packet_path, config
    )
    annotation_package["feature_grounding"]["artifact"] = artifact_pointer(
        grounding_path, config
    )
    item_json = save_item(config, item, package)
    return [packet_path, grounding_path, item_json]
