"""Manufacturing-feature graphs constructed only from deterministic fact packets."""

from __future__ import annotations

import math
from typing import Any, Mapping


class FeatureGraphError(ValueError):
    """Raised when a deterministic fact packet cannot form a stable feature graph."""


def build_feature_graph(fact_packet: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(fact_packet, Mapping):
        raise FeatureGraphError("fact packet must be a mapping")
    item_id = _required_string(fact_packet, "item_id")
    faces = _entity_index(fact_packet.get("face_table", []), "face")
    edges = _entity_index(fact_packet.get("edge_table", []), "edge")
    nodes: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    node_ids: set[str] = set()

    def add_node(node: dict[str, Any]) -> None:
        node_id = str(node["feature_id"])
        if node_id in node_ids:
            raise FeatureGraphError(f"duplicate manufacturing feature ID: {node_id}")
        node_ids.add(node_id)
        nodes.append(node)

    def bind(feature_id: str, entity_id: str, entity_kind: str) -> None:
        relations.append(
            {
                "relation_id": f"{feature_id}:binds:{entity_id}",
                "relation_type": "geometry_binding",
                "source_feature_id": feature_id,
                "target_entity_id": entity_id,
                "target_entity_kind": entity_kind,
                "evidence_status": "deterministic_fact_packet",
            }
        )

    inventory = fact_packet.get("hole_and_cavity_inventory", {})
    holes = inventory.get("holes", []) if isinstance(inventory, Mapping) else []
    if not isinstance(holes, list):
        raise FeatureGraphError("hole_and_cavity_inventory.holes must be a list")
    promoted_hole_faces: set[str] = set()
    for index, hole in enumerate(holes):
        if not isinstance(hole, Mapping):
            raise FeatureGraphError("hole inventory entries must be mappings")
        face_id = _required_string(hole, "face_id")
        if face_id not in faces:
            raise FeatureGraphError(f"hole references unknown face {face_id}")
        feature_id = str(hole.get("feature_id") or f"hole:{face_id}")
        dimensions = {
            key: hole[key]
            for key in ("diameter", "depth", "depth_to_diameter", "through_or_blind")
            if key in hole
        }
        add_node(
            {
                "feature_id": feature_id,
                "feature_type": "hole",
                "source_feature_ref": None,
                "face_edge_refs": {"face_ids": [face_id], "edge_ids": []},
                "geometry_signature": faces[face_id].get("signature"),
                "dimensions": dimensions,
                "local_frame": hole.get("axis") or None,
                "through_or_blind": hole.get("through_or_blind", "unknown"),
                "candidate_access_directions": hole.get("candidate_access_directions", []),
                "evidence_status": "geometry_verified",
            }
        )
        bind(feature_id, face_id, "face")
        promoted_hole_faces.add(face_id)

    assessments = inventory.get("all_cylindrical_face_assessments", []) if isinstance(inventory, Mapping) else []
    if not isinstance(assessments, list):
        raise FeatureGraphError("cylindrical face assessments must be a list")
    for assessment in assessments:
        if not isinstance(assessment, Mapping):
            continue
        face_id = assessment.get("face_id")
        if not isinstance(face_id, str) or face_id not in faces or face_id in promoted_hole_faces:
            continue
        feature_id = f"cylindrical-candidate:{face_id}"
        add_node(
            {
                "feature_id": feature_id,
                "feature_type": "cylindrical_surface_candidate",
                "source_feature_ref": None,
                "face_edge_refs": {"face_ids": [face_id], "edge_ids": []},
                "geometry_signature": faces[face_id].get("signature"),
                "dimensions": {
                    key: assessment[key]
                    for key in ("diameter", "depth", "depth_to_diameter")
                    if key in assessment
                },
                "local_frame": assessment.get("axis") or None,
                "through_or_blind": "unknown",
                "candidate_access_directions": [],
                "evidence_status": "candidate_only",
            }
        )
        bind(feature_id, face_id, "face")

    for edge_id, edge in sorted(edges.items()):
        signature = edge.get("signature", {})
        if not isinstance(signature, Mapping) or signature.get("geometry_type") != "CIRCLE":
            continue
        radius = signature.get("radius")
        if not _finite_number(radius):
            continue
        feature_id = f"radius-candidate:{edge_id}"
        add_node(
            {
                "feature_id": feature_id,
                "feature_type": "edge_radius_candidate",
                "source_feature_ref": None,
                "face_edge_refs": {"face_ids": [], "edge_ids": [edge_id]},
                "geometry_signature": signature,
                "dimensions": {"radius_mm": float(radius)},
                "local_frame": None,
                "through_or_blind": "not_applicable",
                "candidate_access_directions": [],
                "evidence_status": "candidate_only",
            }
        )
        bind(feature_id, edge_id, "edge")

    for face_id, face in sorted(faces.items()):
        signature = face.get("signature", {})
        if isinstance(signature, Mapping) and signature.get("geometry_type") == "PLANE":
            feature_id = f"planar-region:{face_id}"
            add_node(
                {
                    "feature_id": feature_id,
                    "feature_type": "planar_region",
                    "source_feature_ref": None,
                    "face_edge_refs": {"face_ids": [face_id], "edge_ids": []},
                    "geometry_signature": signature,
                    "dimensions": {},
                    "local_frame": signature.get("normal_at_center"),
                    "through_or_blind": "not_applicable",
                    "candidate_access_directions": [],
                    "evidence_status": "deterministic_geometry",
                }
            )
            bind(feature_id, face_id, "face")

    graph = {
        "graph_version": "cadengbench-p.manufacturing-feature-graph.v1",
        "item_id": item_id,
        "nodes": sorted(nodes, key=lambda node: node["feature_id"]),
        "relations": sorted(relations, key=lambda relation: relation["relation_id"]),
        "construction_boundary": {
            "source_intent_inferred": False,
            "candidate_labels_promoted": False,
            "input_authority": "deterministic_fact_packet",
        },
    }
    validate_feature_graph(graph, fact_packet)
    return graph


def validate_feature_graph(graph: Mapping[str, Any], fact_packet: Mapping[str, Any]) -> None:
    if not isinstance(graph, Mapping):
        raise FeatureGraphError("feature graph must be a mapping")
    faces = _entity_index(fact_packet.get("face_table", []), "face")
    edges = _entity_index(fact_packet.get("edge_table", []), "edge")
    node_ids: set[str] = set()
    for node in graph.get("nodes", []):
        if not isinstance(node, Mapping):
            raise FeatureGraphError("feature graph node must be a mapping")
        node_id = _required_string(node, "feature_id")
        if node_id in node_ids:
            raise FeatureGraphError(f"duplicate graph feature ID: {node_id}")
        node_ids.add(node_id)
        bindings = node.get("face_edge_refs", {})
        if not isinstance(bindings, Mapping):
            raise FeatureGraphError(f"{node_id}: face_edge_refs must be a mapping")
        for face_id in bindings.get("face_ids", []):
            if face_id not in faces:
                raise FeatureGraphError(f"{node_id}: unknown face reference {face_id}")
        for edge_id in bindings.get("edge_ids", []):
            if edge_id not in edges:
                raise FeatureGraphError(f"{node_id}: unknown edge reference {edge_id}")
    relation_ids: set[str] = set()
    for relation in graph.get("relations", []):
        if not isinstance(relation, Mapping):
            raise FeatureGraphError("feature graph relation must be a mapping")
        relation_id = _required_string(relation, "relation_id")
        if relation_id in relation_ids:
            raise FeatureGraphError(f"duplicate graph relation ID: {relation_id}")
        relation_ids.add(relation_id)
        if relation.get("source_feature_id") not in node_ids:
            raise FeatureGraphError(f"{relation_id}: relation source feature is unknown")
        entity_id = relation.get("target_entity_id")
        if relation.get("target_entity_kind") == "face" and entity_id not in faces:
            raise FeatureGraphError(f"{relation_id}: relation targets unknown face")
        if relation.get("target_entity_kind") == "edge" and entity_id not in edges:
            raise FeatureGraphError(f"{relation_id}: relation targets unknown edge")


def _entity_index(value: Any, prefix: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, list):
        raise FeatureGraphError(f"{prefix}_table must be a list")
    result: dict[str, Mapping[str, Any]] = {}
    for entity in value:
        if not isinstance(entity, Mapping):
            raise FeatureGraphError(f"{prefix}_table entries must be mappings")
        entity_id = _required_string(entity, "entity_id")
        if entity_id in result:
            raise FeatureGraphError(f"duplicate {prefix} entity ID: {entity_id}")
        result[entity_id] = entity
    return result


def _required_string(value: Mapping[str, Any], key: str) -> str:
    candidate = value.get(key)
    if not isinstance(candidate, str) or not candidate:
        raise FeatureGraphError(f"missing non-empty {key}")
    return candidate


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )
