from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pipeline.cadengbench_a_dev20 import read_json


JOINT_KINEMATIC_CONTRACTS: dict[str, dict[str, Any]] = {
    "RigidJointType": {
        "dof": 0,
        "allowed_motion": [],
        "required_directions": [],
        "qualification": "direct_single_joint_ready",
        "representation": "fixed_joint",
        "candidate_simulators": ["pybullet_urdf", "mujoco", "sdf"],
        "behavior_checks": [
            "translation_locked_all_axes",
            "rotation_locked_all_axes",
            "constraint_drift_below_tolerance",
        ],
    },
    "RevoluteJointType": {
        "dof": 1,
        "allowed_motion": ["rotation_about_axis"],
        "required_directions": ["rotation_axis"],
        "qualification": "direct_single_joint_ready",
        "representation": "revolute_joint",
        "candidate_simulators": ["pybullet_urdf", "mujoco", "sdf"],
        "behavior_checks": [
            "rotation_about_axis_allowed",
            "translation_along_axis_locked",
            "translation_perpendicular_to_axis_locked",
            "rotation_perpendicular_to_axis_locked",
        ],
    },
    "SliderJointType": {
        "dof": 1,
        "allowed_motion": ["translation_along_axis"],
        "required_directions": ["slide_direction"],
        "qualification": "direct_single_joint_ready",
        "representation": "prismatic_joint",
        "candidate_simulators": ["pybullet_urdf", "mujoco", "sdf"],
        "behavior_checks": [
            "translation_along_axis_allowed",
            "translation_perpendicular_to_axis_locked",
            "rotation_all_axes_locked",
        ],
    },
    "CylindricalJointType": {
        "dof": 2,
        "allowed_motion": ["rotation_about_axis", "translation_along_axis"],
        "required_directions": ["rotation_axis", "slide_direction"],
        "qualification": "compound_joint_ready",
        "representation": "coaxial_revolute_prismatic_compound",
        "candidate_simulators": ["mujoco", "sdf", "compound_urdf"],
        "behavior_checks": [
            "rotation_about_axis_allowed",
            "translation_along_axis_allowed",
            "translation_perpendicular_to_axis_locked",
            "rotation_perpendicular_to_axis_locked",
        ],
    },
    "PlanarJointType": {
        "dof": 3,
        "allowed_motion": [
            "translation_in_plane_primary",
            "translation_in_plane_secondary",
            "rotation_about_plane_normal",
        ],
        "required_directions": [
            "normal_direction",
            "primary_slide_direction",
            "secondary_slide_direction",
        ],
        "qualification": "compound_joint_ready",
        "representation": "two_prismatic_one_revolute_compound",
        "candidate_simulators": ["mujoco", "sdf", "compound_urdf"],
        "behavior_checks": [
            "two_independent_in_plane_translations_allowed",
            "rotation_about_normal_allowed",
            "translation_normal_to_plane_locked",
            "rotation_in_plane_axes_locked",
        ],
    },
    "BallJointType": {
        "dof": 3,
        "allowed_motion": [
            "rotation_about_frame_x",
            "rotation_about_frame_y",
            "rotation_about_frame_z",
        ],
        "required_directions": [
            "pitch_direction",
            "yaw_direction",
            "roll_direction",
        ],
        "qualification": "richer_simulator_ready",
        "representation": "spherical_ball_joint",
        "candidate_simulators": ["mujoco", "sdf"],
        "behavior_checks": [
            "three_independent_rotations_allowed",
            "translation_all_axes_locked",
            "joint_center_drift_below_tolerance",
        ],
    },
    "PinSlotJointType": {
        "dof": 2,
        "allowed_motion": ["rotation_about_pin_axis", "translation_along_slot"],
        "required_directions": ["rotation_axis", "slide_direction"],
        "qualification": "compound_joint_ready",
        "representation": "prismatic_revolute_pin_slot_compound",
        "candidate_simulators": ["mujoco", "sdf", "compound_urdf"],
        "behavior_checks": [
            "rotation_about_pin_axis_allowed",
            "translation_along_slot_allowed",
            "translation_perpendicular_to_slot_locked",
            "off_axis_rotation_locked",
        ],
    },
}


def _valid_vector(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(isinstance(component, (int, float)) and math.isfinite(component) for component in value)
        and math.sqrt(sum(float(component) ** 2 for component in value)) > 1e-9
    )


def _valid_point(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(
            isinstance(component, (int, float)) and math.isfinite(component)
            for component in value
        )
    )


def _unit(value: list[float]) -> list[float]:
    norm = math.sqrt(sum(float(component) ** 2 for component in value))
    return [float(component) / norm for component in value]


def _abs_dot(a: list[float], b: list[float]) -> float:
    a_unit = _unit(a)
    b_unit = _unit(b)
    return abs(sum(x * y for x, y in zip(a_unit, b_unit)))


def _valid_rigid_transform(matrix: Any) -> bool:
    if not isinstance(matrix, list) or len(matrix) != 4:
        return False
    if any(not isinstance(row, list) or len(row) != 4 for row in matrix):
        return False
    rows = [[float(matrix[row][column]) for column in range(3)] for row in range(3)]
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    norm = lambda vector: math.sqrt(dot(vector, vector))
    cross = lambda a, b: [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
    determinant = dot(rows[0], cross(rows[1], rows[2]))
    return (
        all(abs(dot(rows[i], rows[j])) < 1e-5 for i in range(3) for j in range(i + 1, 3))
        and all(abs(norm(row) - 1.0) < 1e-5 for row in rows)
        and abs(abs(determinant) - 1.0) < 1e-5
    )


def audit_joint_pose_evidence(joint: dict[str, Any], tolerance_cm: float = 1e-3) -> dict[str, Any]:
    """Check that the source placement evidence needed by the simulator is usable.

    Fusion joint entities are mating references, not two copies of one joint frame. Their
    origins and directions may differ because the joint's offset, angle, and flip fields
    define the relation between them. Consequently those differences are diagnostics only.
    """
    first = joint.get("geometry_or_origin_one") or {}
    second = joint.get("geometry_or_origin_two") or {}
    errors = []
    if not _valid_rigid_transform(first.get("transform_matrix")):
        errors.append("invalid_body_a_occurrence_transform")
    if not _valid_rigid_transform(second.get("transform_matrix")):
        errors.append("invalid_body_b_occurrence_transform")
    axis_a = first.get("axis_line") or {}
    axis_b = second.get("axis_line") or {}
    origin_a = axis_a.get("origin")
    origin_b = axis_b.get("origin")
    direction_a = axis_a.get("direction")
    direction_b = axis_b.get("direction")
    if not _valid_point(origin_a):
        errors.append("invalid_body_a_selected_origin")
    if not _valid_point(origin_b):
        errors.append("invalid_body_b_selected_origin")
    if not _valid_vector(direction_a):
        errors.append("invalid_body_a_selected_direction")
    if not _valid_vector(direction_b):
        errors.append("invalid_body_b_selected_direction")

    delta = None
    separation = None
    if _valid_point(origin_a) and _valid_point(origin_b):
        origin_a = [float(value) for value in origin_a]
        origin_b = [float(value) for value in origin_b]
        delta = [b - a for a, b in zip(origin_a, origin_b)]
        separation = math.sqrt(sum(value * value for value in delta))
    alignment = _abs_dot(direction_a, direction_b) if _valid_vector(direction_a) and _valid_vector(direction_b) else None

    return {
        "schema": "cadengbench_a_a3_pose_evidence_audit_v2",
        "status": "ready" if not errors else "manual_review",
        "joint_type": joint.get("fusion_joint_type"),
        "origin_a_cm": origin_a,
        "origin_b_cm": origin_b,
        "origin_delta_cm": delta,
        "origin_separation_cm": separation,
        "selected_direction_abs_dot": alignment,
        "tolerance_cm": tolerance_cm,
        "inter_entity_relation_is_diagnostic_only": True,
        "selected_geometry_axis_alignment_required": False,
        "errors": errors,
    }


def qualify_joint_for_a3(joint: dict[str, Any]) -> dict[str, Any]:
    joint_type = joint.get("fusion_joint_type")
    contract = JOINT_KINEMATIC_CONTRACTS.get(str(joint_type))
    errors: list[str] = []
    if contract is None:
        errors.append(f"unsupported Fusion joint type: {joint_type}")
        contract = {
            "dof": None,
            "allowed_motion": [],
            "required_directions": [],
            "qualification": "blocked_invalid_source",
            "representation": None,
            "candidate_simulators": [],
            "behavior_checks": [],
        }

    if not joint.get("body_a") or not joint.get("body_b"):
        errors.append("missing body reference")
    if joint.get("body_a") == joint.get("body_b"):
        errors.append("joint references the same body on both sides")
    axis = joint.get("axis") or {}
    if not _valid_point(axis.get("origin")):
        errors.append("missing or invalid joint origin")

    motion = joint.get("motion_semantics") or {}
    directions = motion.get("resolved_directions") or {}
    for name in contract["required_directions"]:
        if not _valid_vector(directions.get(name)):
            errors.append(f"missing or invalid motion direction: {name}")
    unresolved = motion.get("unresolved_direction_labels") or {}
    if unresolved:
        errors.append("unresolved Fusion direction labels: " + ", ".join(sorted(unresolved)))

    orthogonality_checks = []
    if joint_type == "CylindricalJointType" and all(
        _valid_vector(directions.get(name)) for name in ("rotation_axis", "slide_direction")
    ):
        alignment = _abs_dot(directions["rotation_axis"], directions["slide_direction"])
        orthogonality_checks.append(
            {"vectors": ["rotation_axis", "slide_direction"], "expected": "parallel", "abs_dot": alignment}
        )
        if alignment < 0.999:
            errors.append("cylindrical rotation and slide directions are not coaxial")
    if joint_type == "PinSlotJointType" and all(
        _valid_vector(directions.get(name)) for name in ("rotation_axis", "slide_direction")
    ):
        alignment = _abs_dot(directions["rotation_axis"], directions["slide_direction"])
        orthogonality_checks.append(
            {"vectors": ["rotation_axis", "slide_direction"], "expected": "orthogonal", "abs_dot": alignment}
        )
        if alignment > 1e-5:
            errors.append("pin-slot rotation and slide directions are not orthogonal")
    if joint_type == "PlanarJointType" and all(
        _valid_vector(directions.get(name))
        for name in ("normal_direction", "primary_slide_direction", "secondary_slide_direction")
    ):
        pairs = (
            ("normal_direction", "primary_slide_direction"),
            ("normal_direction", "secondary_slide_direction"),
            ("primary_slide_direction", "secondary_slide_direction"),
        )
        for first, second in pairs:
            alignment = _abs_dot(directions[first], directions[second])
            orthogonality_checks.append(
                {"vectors": [first, second], "expected": "orthogonal", "abs_dot": alignment}
            )
            if alignment > 1e-5:
                errors.append(f"planar frame is not orthogonal: {first}, {second}")

    qualification = "blocked_invalid_source" if errors else contract["qualification"]
    return {
        "schema": "cadengbench_a_a3_joint_qualification_v1",
        "joint_id": joint.get("id"),
        "source_index": joint.get("source_index"),
        "joint_type": joint_type,
        "body_a": joint.get("body_a"),
        "body_b": joint.get("body_b"),
        "source_semantics": "alternative_known_positive_not_simultaneous_constraint",
        "qualification": qualification,
        "dof": contract["dof"],
        "allowed_motion": contract["allowed_motion"],
        "required_directions": contract["required_directions"],
        "resolved_directions": directions,
        "joint_origin": axis.get("origin"),
        "limit_groups": motion.get("limit_groups") or {},
        "representation": contract["representation"],
        "candidate_simulators": contract["candidate_simulators"],
        "behavior_checks": contract["behavior_checks"],
        "frame_checks": orthogonality_checks,
        "errors": errors,
    }


def build_a3_qualification_inventory(subset_dir: str | Path) -> dict[str, Any]:
    subset_dir = Path(subset_dir)
    assemblies = []
    records = []
    for assembly_dir in sorted((subset_dir / "assemblies").iterdir()):
        master_path = assembly_dir / "ground_truth" / "master.json"
        if not master_path.is_file():
            continue
        master = read_json(master_path)
        alternatives = [qualify_joint_for_a3(joint) for joint in master.get("joints", [])]
        records.extend(alternatives)
        assemblies.append(
            {
                "assembly_id": master.get("joint_set_id"),
                "source_semantics": "joint alternatives are qualified independently",
                "alternative_count": len(alternatives),
                "qualification_counts": dict(
                    sorted(Counter(record["qualification"] for record in alternatives).items())
                ),
                "master_path": str(master_path),
                "alternatives": alternatives,
            }
        )

    qualification_counts = Counter(record["qualification"] for record in records)
    type_qualification_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        type_qualification_counts[str(record["joint_type"])][record["qualification"]] += 1
    return {
        "schema": "cadengbench_a_a3_qualification_inventory_v1",
        "scope": "construction_inventory_not_model_evaluation",
        "subset_dir": str(subset_dir),
        "assembly_count": len(assemblies),
        "alternative_joint_count": len(records),
        "qualification_counts": dict(sorted(qualification_counts.items())),
        "joint_type_qualification_counts": {
            joint_type: dict(sorted(counts.items()))
            for joint_type, counts in sorted(type_qualification_counts.items())
        },
        "assemblies": assemblies,
    }
