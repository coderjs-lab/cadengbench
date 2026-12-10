from __future__ import annotations

from pipeline.cadengbench_a_kinematics import audit_joint_pose_evidence, qualify_joint_for_a3


def _joint(joint_type: str, directions: dict) -> dict:
    return {
        "id": "joint_set_00001_joint_0",
        "source_index": 0,
        "fusion_joint_type": joint_type,
        "body_a": "part_a",
        "body_b": "part_b",
        "axis": {"origin": [0.0, 0.0, 0.0], "direction": [0.0, 0.0, 1.0]},
        "motion_semantics": {
            "resolved_directions": directions,
            "unresolved_direction_labels": {},
            "limit_groups": {},
        },
    }


def test_revolute_is_direct_single_joint_ready() -> None:
    result = qualify_joint_for_a3(
        _joint("RevoluteJointType", {"rotation_axis": [0.0, 0.0, 1.0]})
    )

    assert result["qualification"] == "direct_single_joint_ready"
    assert result["dof"] == 1
    assert "rotation_about_axis_allowed" in result["behavior_checks"]


def test_pin_slot_is_compound_ready_with_orthogonal_directions() -> None:
    result = qualify_joint_for_a3(
        _joint(
            "PinSlotJointType",
            {
                "rotation_axis": [0.0, 0.0, 1.0],
                "slide_direction": [1.0, 0.0, 0.0],
            },
        )
    )

    assert result["qualification"] == "compound_joint_ready"
    assert result["dof"] == 2
    assert result["frame_checks"][0]["expected"] == "orthogonal"


def test_ball_requires_richer_simulator() -> None:
    result = qualify_joint_for_a3(
        _joint(
            "BallJointType",
            {
                "pitch_direction": [0.0, 0.0, 1.0],
                "yaw_direction": [1.0, 0.0, 0.0],
                "roll_direction": [0.0, -1.0, 0.0],
            },
        )
    )

    assert result["qualification"] == "richer_simulator_ready"
    assert result["representation"] == "spherical_ball_joint"


def test_missing_required_direction_blocks_qualification() -> None:
    result = qualify_joint_for_a3(_joint("SliderJointType", {}))

    assert result["qualification"] == "blocked_invalid_source"
    assert "missing or invalid motion direction: slide_direction" in result["errors"]


def test_pin_slot_nonorthogonal_directions_are_blocked() -> None:
    result = qualify_joint_for_a3(
        _joint(
            "PinSlotJointType",
            {
                "rotation_axis": [0.0, 0.0, 1.0],
                "slide_direction": [0.0, 0.0, 1.0],
            },
        )
    )

    assert result["qualification"] == "blocked_invalid_source"
    assert "pin-slot rotation and slide directions are not orthogonal" in result["errors"]


def _pose_joint(joint_type: str, origin_b: list[float], directions: dict) -> dict:
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    return {
        "fusion_joint_type": joint_type,
        "geometry_or_origin_one": {
            "transform_matrix": identity,
            "axis_line": {"origin": [0, 0, 0], "direction": [0, 0, 1]},
        },
        "geometry_or_origin_two": {
            "transform_matrix": identity,
            "axis_line": {"origin": origin_b, "direction": [0, 0, 1]},
        },
        "motion_semantics": {"resolved_directions": directions},
    }


def test_slider_pose_allows_origin_separation_along_slide_direction() -> None:
    result = audit_joint_pose_evidence(
        _pose_joint("SliderJointType", [0.7, 0.0, 0.0], {"slide_direction": [1.0, 0.0, 0.0]})
    )

    assert result["status"] == "ready"
    assert result["inter_entity_relation_is_diagnostic_only"] is True


def test_revolute_pose_allows_distinct_mating_reference_origins() -> None:
    result = audit_joint_pose_evidence(_pose_joint("RevoluteJointType", [0.1, 0.0, 0.0], {}))

    assert result["status"] == "ready"


def test_pose_rejects_invalid_occurrence_transform() -> None:
    joint = _pose_joint("RigidJointType", [0.0, 0.0, 0.0], {})
    joint["geometry_or_origin_two"]["transform_matrix"] = None

    result = audit_joint_pose_evidence(joint)

    assert result["status"] == "manual_review"
    assert "invalid_body_b_occurrence_transform" in result["errors"]
