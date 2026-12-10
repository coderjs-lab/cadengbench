"""Compile bounded, evidence-addressable facts for zero-to-CAD annotation."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from cadengbench.pipeline.io import read_json, sha256_json


def _fact(
    fact_id: str,
    kind: str,
    value: Any,
    unit: str | None,
    authority: str,
    source_pointer: str,
    check_kind: str,
    *,
    public_eligible: bool = True,
) -> dict[str, Any]:
    return {
        "fact_id": fact_id,
        "kind": kind,
        "value": value,
        "unit": unit,
        "authority": authority,
        "source_pointer": source_pointer,
        "check_kind": check_kind,
        "public_eligible": public_eligible,
    }


def _rounded_tuple(value: Any, digits: int = 6) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(round(float(component), digits) for component in value)


def build_fact_registry(
    item_document: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
    include_digest: bool = True,
) -> dict[str, Any]:
    package = item_document["multimodal_annotation_package"]
    wrapped = package["deterministic_fact_packet"]
    packet = wrapped.get("value") or {}
    if not isinstance(packet, Mapping):
        raise ValueError("deterministic fact packet is unavailable")
    item_id = str(package["item_id"])
    facts: list[dict[str, Any]] = []
    body_count = int(packet.get("body_count", 0))
    facts.append(
        _fact(
            "FACT-BODY-COUNT",
            "body_count",
            body_count,
            "1",
            "D1_deterministic_geometry",
            "/body_count",
            "solid_count",
        )
    )
    bbox = packet.get("bbox") or {}
    for axis, key in (("X", "xlen"), ("Y", "ylen"), ("Z", "zlen")):
        if isinstance(bbox.get(key), (int, float)):
            facts.append(
                _fact(
                    f"FACT-ENVELOPE-{axis}",
                    "envelope_dimension",
                    float(bbox[key]),
                    "mm",
                    "D1_deterministic_geometry",
                    f"/bbox/{key}",
                    "bbox_dimension",
                )
            )
    face_centers = {
        str(value.get("entity_id")): (value.get("signature") or {}).get("center")
        for value in packet.get("face_table", [])
        if isinstance(value, Mapping)
    }
    hole_inventory = packet.get("hole_and_cavity_inventory") or {}
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for hole in hole_inventory.get("holes", []) if isinstance(hole_inventory, Mapping) else []:
        if not isinstance(hole, Mapping):
            continue
        key = (
            round(float(hole.get("diameter", 0.0)), 6),
            round(float(hole.get("depth", 0.0)), 6),
            _rounded_tuple(hole.get("axis_direction")),
        )
        groups[key].append(hole)
    for index, (key, holes) in enumerate(sorted(groups.items()), 1):
        diameter, depth, axis = key
        centers = []
        feature_ids = []
        for hole in holes:
            feature_ids.append(str(hole.get("feature_id")))
            center = face_centers.get(str(hole.get("face_id")))
            if isinstance(center, list):
                centers.append([round(float(component), 6) for component in center])
        facts.append(
            _fact(
                f"FACT-HOLE-GROUP-{index:03d}",
                "cylindrical_opening_group",
                {
                    "quantity": len(holes),
                    "diameter": diameter,
                    "depth": depth,
                    "axis_direction": list(axis),
                    "centers": centers,
                    "feature_ids": feature_ids,
                    "recognition_status": "deterministic_hole_candidate",
                },
                "mm",
                "D1_deterministic_geometry",
                "/hole_and_cavity_inventory/holes",
                "cylindrical_opening_group",
            )
        )
    editable = [
        value
        for value in packet.get("parameter_table", [])
        if isinstance(value, Mapping)
        and value.get("editable") is True
        and isinstance(value.get("base_value"), (int, float))
    ]
    for index, parameter in enumerate(
        sorted(editable, key=lambda value: (str(value.get("semantic_name")), str(value.get("parameter_id"))))[:64],
        1,
    ):
        facts.append(
            _fact(
                f"FACT-PARAMETER-{index:03d}",
                "editable_source_parameter",
                {
                    "semantic_name": str(parameter.get("semantic_name") or "editable parameter"),
                    "nominal": float(parameter["base_value"]),
                    "parameter_id": str(parameter.get("parameter_id")),
                    "feature_ref": parameter.get("feature_ref"),
                },
                str(parameter.get("unit") or "unit_needs_binding"),
                str(parameter.get("authority") or "S0_source_explicit"),
                str(parameter.get("source_pointer") or "/parameter_table"),
                "source_parameter_binding",
            )
        )
    operation_sequence = packet.get("operation_sequence") or []
    if operation_sequence:
        facts.append(
            _fact(
                "FACT-OPERATION-SUMMARY",
                "construction_operation_summary",
                {
                    "operation_count": len(operation_sequence),
                    "operation_types": sorted(
                        {
                            str(value.get("operation_type") or value.get("type") or value)
                            for value in operation_sequence
                        }
                    ),
                },
                None,
                "S0_source_explicit",
                "/operation_sequence",
                "history_summary",
                public_eligible=False,
            )
        )
    for index, relation in enumerate(packet.get("constraint_relations") or [], 1):
        if isinstance(relation, Mapping):
            facts.append(
                _fact(
                    f"FACT-CONSTRAINT-{index:03d}",
                    "source_constraint_relation",
                    dict(relation),
                    None,
                    str(relation.get("authority") or "S0_source_explicit"),
                    f"/constraint_relations/{index-1}",
                    "constraint_relation",
                )
            )
    source_identity = package.get("source_identity") or {}
    source_context = {
        "source_key": source_identity.get("source_key"),
        "source_family": None,
        "source_standard_label": None,
        "standard_compliance_claimed": False,
        "source_author_intent_claimed": False,
    }
    for artifact in source_identity.get("source_artifacts", []):
        if not isinstance(artifact, Mapping):
            continue
        path = str(artifact.get("path", ""))
        if path.endswith("source_row.json"):
            candidate = Path(path)
            if repo_root is not None and not candidate.is_absolute():
                candidate = repo_root / candidate
            if candidate.is_file():
                row = read_json(candidate)
                source_context["source_family"] = row.get("family")
                source_context["source_standard_label"] = row.get("standard")
            break
    registry_body = {
        "schema_version": "cadengbench-p.zero-to-cad-fact-registry.v1",
        "item_id": item_id,
        "units": "mm",
        "source_context": source_context,
        "facts": facts,
        "authority_boundary": {
            "llm_may_create_authoritative_numeric_facts": False,
            "llm_may_claim_source_author_intent": False,
            "llm_may_act_as_evaluator": False,
            "benchmark_scenarios_must_be_labelled": True,
        },
    }
    if include_digest:
        return {**registry_body, "registry_sha256": sha256_json(registry_body)}
    return registry_body


def visual_projection(item_document: Mapping[str, Any]) -> dict[str, Any]:
    package = item_document["multimodal_annotation_package"]
    manifest = (package["visual_asset_manifest"].get("value") or {})
    assets = []
    for view in manifest.get("core_views", []):
        if not isinstance(view, Mapping) or view.get("view_id") not in {
            "iso_front_right_top",
            "iso_rear_left_top",
        }:
            continue
        shaded = (view.get("render_modes") or {}).get("shaded") or {}
        if isinstance(shaded.get("path"), str):
            assets.append(
                {
                    "artifact_id": f"VIS-{str(view['view_id']).upper()}",
                    "view_id": view["view_id"],
                    "role": "isometric_overview",
                    "path": shaded["path"],
                    "sha256": shaded.get("sha256"),
                    "model_facing_eligible": True,
                }
            )
    engineering = manifest.get("engineering_sheet") or {}
    raster = engineering.get("raster") or {}
    if isinstance(raster.get("path"), str):
        assets.append(
            {
                "artifact_id": "VIS-ENGINEERING-4VIEW",
                "view_id": "engineering_4view",
                "role": "engineering_view_sheet",
                "path": raster["path"],
                "sha256": raster.get("sha256"),
                "model_facing_eligible": True,
            }
        )
    contact = (manifest.get("vlm_view_bundle") or {}).get("contact_sheet") or {}
    if isinstance(contact.get("path"), str):
        assets.append(
            {
                "artifact_id": "VIS-VLM-ORBIT-CONTACT",
                "view_id": "vlm_orbit_contact_sheet",
                "role": "annotation_only_orbit_sheet",
                "path": contact["path"],
                "sha256": contact.get("sha256"),
                "model_facing_eligible": False,
            }
        )
    return {
        "schema_version": "cadengbench-p.zero-to-cad-visual-projection.v1",
        "item_id": package["item_id"],
        "assets": assets,
        "hidden_modalities": [
            "face_id_masks",
            "feature_id_masks",
            "depth",
            "surface_normals",
            "source_cad",
            "source_history",
            "mesh",
            "brep",
        ],
    }
