"""Evidence-separated material, process, standards, and DFM annotations."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .config import ItemConfig, PipelineConfig
from .io import read_json, relative_posix, write_json
from .item import available, artifact_pointer, load_item, save_item


MANUFACTURING_VERSION = "cadengbench-p.manufacturing-annotations.v1"


def _vec(value: Any) -> tuple[float, float, float]:
    return (float(value.x), float(value.y), float(value.z))


def _dot(first: tuple[float, float, float], second: tuple[float, float, float]) -> float:
    return sum(a * b for a, b in zip(first, second))


def _sub(first: tuple[float, float, float], second: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(a - b for a, b in zip(first, second))


def _norm(value: tuple[float, float, float]) -> float:
    return math.sqrt(_dot(value, value))


def _unit(value: tuple[float, float, float]) -> tuple[float, float, float]:
    length = _norm(value)
    if length <= 1e-12:
        return (0.0, 0.0, 0.0)
    return tuple(component / length for component in value)


def _planar_spacing_candidates(shape: Any) -> list[dict[str, Any]]:
    planes = []
    for raw_index, face in enumerate(shape.Faces()):
        try:
            if str(face.geomType()).upper() != "PLANE":
                continue
            planes.append(
                {
                    "raw_face_index": raw_index,
                    "normal": _unit(_vec(face.normalAt())),
                    "center": _vec(face.Center()),
                    "area": float(face.Area()),
                }
            )
        except Exception:
            continue
    if not planes:
        return []
    max_area = max(record["area"] for record in planes)
    bbox = shape.BoundingBox()
    minimum_model_dimension = max(min(bbox.xlen, bbox.ylen, bbox.zlen), 1e-6)
    minimum_primary_spacing = max(1e-4, minimum_model_dimension * 0.02)
    candidates = []
    for index, first in enumerate(planes):
        for second in planes[index + 1 :]:
            if abs(_dot(first["normal"], second["normal"])) < 0.985:
                continue
            distance = abs(_dot(_sub(second["center"], first["center"]), first["normal"]))
            if distance <= 1e-7:
                continue
            candidates.append(
                {
                    "value_mm": round(distance, 7),
                    "method": "parallel_planar_face_spacing",
                    "raw_face_indices": [first["raw_face_index"], second["raw_face_index"]],
                    "face_areas_mm2": [round(first["area"], 7), round(second["area"], 7)],
                    "primary_candidate": first["area"] >= 0.01 * max_area
                    and second["area"] >= 0.01 * max_area
                    and distance >= minimum_primary_spacing,
                    "primary_spacing_floor_mm": round(minimum_primary_spacing, 7),
                }
            )
    return sorted(candidates, key=lambda value: value["value_mm"])


def _coaxial_wall_candidates(shape: Any) -> list[dict[str, Any]]:
    cylinders = []
    for raw_index, face in enumerate(shape.Faces()):
        try:
            if str(face.geomType()).upper() != "CYLINDER":
                continue
            cylinder = face._geomAdaptor().Cylinder()
            axis = cylinder.Axis()
            direction = _unit(
                (axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z())
            )
            location = (axis.Location().X(), axis.Location().Y(), axis.Location().Z())
            u_min, u_max, v_min, v_max = face.uvBounds()
            normal, point = face.normalAt((u_min + u_max) / 2.0, (v_min + v_max) / 2.0)
            point_value = _vec(point)
            along = _dot(_sub(point_value, location), direction)
            axis_point = tuple(location[i] + direction[i] * along for i in range(3))
            radial = _unit(_sub(point_value, axis_point))
            internal = _dot(_unit(_vec(normal)), radial) < -0.5
            cylinders.append(
                {
                    "raw_face_index": raw_index,
                    "radius": float(cylinder.Radius()),
                    "axis_direction": direction,
                    "axis_location": location,
                    "internal": internal,
                }
            )
        except Exception:
            continue
    candidates = []
    for index, first in enumerate(cylinders):
        for second in cylinders[index + 1 :]:
            if first["internal"] == second["internal"]:
                continue
            if abs(_dot(first["axis_direction"], second["axis_direction"])) < 0.985:
                continue
            offset = _sub(second["axis_location"], first["axis_location"])
            along = _dot(offset, first["axis_direction"])
            perpendicular = tuple(
                offset[i] - first["axis_direction"][i] * along for i in range(3)
            )
            if _norm(perpendicular) > 1e-4:
                continue
            thickness = abs(first["radius"] - second["radius"])
            if thickness <= 1e-7:
                continue
            candidates.append(
                {
                    "value_mm": round(thickness, 7),
                    "method": "coaxial_internal_external_radius_delta",
                    "raw_face_indices": [first["raw_face_index"], second["raw_face_index"]],
                }
            )
    return sorted(candidates, key=lambda value: value["value_mm"])


def wall_thickness_candidates(shape: Any, *, item_id: str) -> list[dict[str, Any]]:
    """Return deterministic wall-spacing candidates with stable local IDs."""
    bbox = shape.BoundingBox()
    candidates = [
        {
            "value_mm": round(min(bbox.xlen, bbox.ylen, bbox.zlen), 7),
            "method": "bounding_box_min_dimension_upper_bound",
            "primary_candidate": False,
        },
        *_planar_spacing_candidates(shape),
        *_coaxial_wall_candidates(shape),
    ]
    candidates.sort(
        key=lambda value: (
            float(value["value_mm"]),
            str(value.get("method", "")),
            tuple(value.get("raw_face_indices", [])),
        )
    )
    return [
        {**candidate, "feature_id": f"wall-proxy:{item_id}:{index:04d}"}
        for index, candidate in enumerate(candidates)
    ]


def _load_profile_catalog(config: PipelineConfig) -> dict[str, Any]:
    profile_value = config.manufacturing.get("profile_catalog")
    if not profile_value:
        return {"materials": {}, "processes": {}, "scenarios": {}}
    raw = read_json(config.repo_root / profile_value)
    materials_value = raw.get("materials") or raw.get("material_cards") or []
    processes_value = raw.get("processes") or raw.get("process_profiles") or []
    scenarios_value = raw.get("scenarios") or raw.get("item_scenarios") or []

    def index(value: Any, id_keys: tuple[str, ...]) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        records = {}
        for record in value:
            record_id = next((record.get(key) for key in id_keys if record.get(key)), None)
            if record_id:
                records[record_id] = record
        return records

    return {
        "materials": index(materials_value, ("material_id", "material_card_id")),
        "processes": index(processes_value, ("process_id", "process_profile_id")),
        "scenarios": index(scenarios_value, ("scenario_id",)),
        "source_evidence_overrides": raw.get("source_evidence_overrides") or [],
        "catalog_metadata": {
            key: raw.get(key)
            for key in ("schema_version", "catalog_version", "scope", "policy")
            if raw.get(key) is not None
        },
    }


def derive_manufacturing(config: PipelineConfig, item: ItemConfig) -> list[Path]:
    import cadquery as cq

    item_root = config.output_root / "items" / item.item_id
    package = load_item(config, item)
    annotation_package = package["multimodal_annotation_package"]
    facts_path = (
        config.repo_root
        / annotation_package["deterministic_fact_packet"]["artifact"]["path"]
    )
    facts = read_json(facts_path)
    shape = cq.importers.importStep(str(item_root / "source" / item.canonical_step)).val()
    wall_candidates = wall_thickness_candidates(shape, item_id=item.item_id)
    primary = [record for record in wall_candidates if record.get("primary_candidate", True)]
    wall_measurement = {
        "measurement_id": f"{item.item_id}:dfm:wall_thickness_proxy",
        "check_family": "minimum_wall_thickness",
        "measurement_kind": "geometry_proxy_not_global_thickness_solution",
        "minimum_candidate_mm": primary[0]["value_mm"] if primary else None,
        "candidates": wall_candidates[:200],
        "threshold": None,
        "threshold_evidence": None,
        "compliance_verdict": "not_evaluated_no_frozen_applicable_threshold",
        "authority": "D1_deterministic_geometry",
        "limitations": [
            "Parallel-face and coaxial-cylinder spacing are candidate wall measurements, not a medial-axis thickness field.",
            "No manufacturing-process pass/fail conclusion is made.",
        ],
    }
    holes = facts["hole_and_cavity_inventory"]["holes"]
    hole_measurement = {
        "measurement_id": f"{item.item_id}:dfm:minimum_hole_geometry",
        "check_family": "minimum_hole_geometry",
        "hole_count": len(holes),
        "minimum_diameter_mm": min((hole["diameter"] for hole in holes), default=None),
        "maximum_depth_to_diameter": max(
            (hole["depth_to_diameter"] for hole in holes), default=None
        ),
        "holes": holes,
        "diameter_threshold": None,
        "depth_ratio_threshold": None,
        "threshold_evidence": None,
        "compliance_verdict": "not_evaluated_no_frozen_applicable_threshold",
        "authority": "D1_deterministic_geometry",
        "limitations": facts["hole_and_cavity_inventory"]["limitations"],
    }
    source_text = facts.get("source_text_facts") or {}
    source_evidence = {
        "material": None,
        "manufacturing_process": None,
        "part_family": source_text.get("family"),
        "standards": [],
        "pmi": None,
        "tolerances": None,
        "surface_finish": None,
        "authority": "S0_source_explicit",
    }
    if source_text.get("standard"):
        source_evidence["standards"].append(
            {
                "standard_id": source_text["standard"],
                "source_status": "source_explicit_label",
                "compliance_status": "not_independently_verified",
                "source_pointer": "/deterministic_fact_packet/source_text_facts/standard",
            }
        )
    source_evidence.update(item.extra.get("source_manufacturing_evidence") or {})

    catalog = _load_profile_catalog(config)
    scenario_id = item.extra.get("manufacturing_scenario_id")
    scenario = deepcopy_json((catalog.get("scenarios") or {}).get(scenario_id)) if scenario_id else None
    material_card = None
    process_profile = None
    if scenario:
        material_id = scenario.get("material_card_ref")
        process_id = scenario.get("process_profile_ref")
        material_card = deepcopy_json((catalog.get("materials") or {}).get(material_id))
        process_profile = deepcopy_json((catalog.get("processes") or {}).get(process_id))
        scenario["scenario_id"] = scenario_id
        scenario["origin"] = "benchmark_assigned"
        scenario["source_intent_claimed"] = False
        scenario["validation_status"] = "pilot_condition_needs_domain_review"
    manufacturing_features = []
    relations = []
    for hole in holes:
        manufacturing_features.append(
            {
                "feature_id": hole["feature_id"],
                "feature_type": "hole",
                "face_ids": [hole["face_id"]],
                "dimensions": {
                    "diameter_mm": hole["diameter"],
                    "depth_mm": hole["depth"],
                    "depth_to_diameter": hole["depth_to_diameter"],
                },
                "recognition_authority": "D1_deterministic_geometry",
                "process_interpretation": "candidate_only",
            }
        )
    annotations = {
        "annotation_version": MANUFACTURING_VERSION,
        "item_id": item.item_id,
        "source_manufacturing_evidence": source_evidence,
        "material_process_scenario": scenario,
        "material_card": material_card,
        "process_profile": process_profile,
        "standards_tolerance_finish_context": {
            "source_standard_labels": source_evidence["standards"],
            "benchmark_requirements": [],
            "tolerance_profile": scenario.get("tolerance_profile_ref") if scenario else None,
            "surface_finish_profile": scenario.get("surface_finish_profile_ref") if scenario else None,
        },
        "manufacturing_feature_graph": {
            "nodes": manufacturing_features,
            "relations": relations,
            "status": "geometry_candidates_only",
        },
        "deterministic_dfm_measurements": [wall_measurement, hole_measurement],
        "dfm_check_contracts": [
            {
                "check_id": "minimum_wall_thickness",
                "measurement_ref": wall_measurement["measurement_id"],
                "applicability": "requires_frozen_process_material_condition",
                "threshold_ref": None,
                "output_semantics": "measurement_only_until_threshold_is_evidence_backed",
            },
            {
                "check_id": "minimum_hole_geometry",
                "measurement_ref": hole_measurement["measurement_id"],
                "applicability": "requires_frozen_process_tool_or_process_capability",
                "threshold_ref": None,
                "output_semantics": "measurement_only_until_threshold_is_evidence_backed",
            },
        ],
        "functional_dfm_repair_annotations": [],
        "future_cam_fields": {
            "process_plan": None,
            "toolpath": None,
            "gcode": None,
            "cam_simulation": None,
            "status": "not_applicable_current_scope",
        },
        "annotation_boundary": {
            "geometry_measurements_are_compliance_labels": False,
            "benchmark_scenario_claims_source_intent": False,
            "llm_memory_thresholds_allowed": False,
            "cam_generated": False,
        },
    }
    # Preserve manufacturing artifacts already frozen into annotation bundles.
    output_dir = item_root / "domain" / "manufacturing" / "v2"
    output_path = output_dir / "material_process_dfm_annotations.json"
    write_json(output_path, annotations)
    package = load_item(config, item)
    annotation_package = package["multimodal_annotation_package"]
    annotation_package["material_process_annotations"] = available(
        annotations, "D1_deterministic_geometry", [relative_posix(facts_path, config.repo_root)]
    )
    annotation_package["material_process_annotations"]["artifact"] = artifact_pointer(
        output_path, config
    )
    item_json = save_item(config, item, package)
    return [output_path, item_json]


def deepcopy_json(value: Any) -> Any:
    import json

    return json.loads(json.dumps(value)) if value is not None else None
