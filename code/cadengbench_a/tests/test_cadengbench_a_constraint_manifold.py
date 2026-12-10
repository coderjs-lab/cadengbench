from __future__ import annotations

import math
from copy import deepcopy

import pytest

from pipeline.cadengbench_a_constraint_manifold import (
    score_constraint_manifold_pose,
)


JOINT_TYPES = (
    "RigidJointType",
    "RevoluteJointType",
    "SliderJointType",
    "CylindricalJointType",
    "PlanarJointType",
    "PinSlotJointType",
    "BallJointType",
)

ORIGIN = [1.0, -2.0, 0.5]
TRUTH_TRANSLATION = [2.0, 3.0, 4.0]


def _rotation(axis: list[float], angle: float) -> list[list[float]]:
    x, y, z = axis
    cosine = math.cos(angle)
    sine = math.sin(angle)
    one_minus = 1.0 - cosine
    return [
        [
            cosine + x * x * one_minus,
            x * y * one_minus - z * sine,
            x * z * one_minus + y * sine,
        ],
        [
            y * x * one_minus + z * sine,
            cosine + y * y * one_minus,
            y * z * one_minus - x * sine,
        ],
        [
            z * x * one_minus - y * sine,
            z * y * one_minus + x * sine,
            cosine + z * z * one_minus,
        ],
    ]


def _matvec(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [
        sum(matrix[row][column] * vector[column] for column in range(3))
        for row in range(3)
    ]


def _add(first: list[float], second: list[float]) -> list[float]:
    return [a + b for a, b in zip(first, second)]


def _sub(first: list[float], second: list[float]) -> list[float]:
    return [a - b for a, b in zip(first, second)]


def _matrix_to_quaternion(matrix: list[list[float]]) -> list[float]:
    r00, r01, r02 = matrix[0]
    r10, r11, r12 = matrix[1]
    r20, r21, r22 = matrix[2]
    trace = r00 + r11 + r22
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return [
            (r21 - r12) / scale,
            (r02 - r20) / scale,
            (r10 - r01) / scale,
            0.25 * scale,
        ]
    if r00 > r11 and r00 > r22:
        scale = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        return [
            0.25 * scale,
            (r01 + r10) / scale,
            (r02 + r20) / scale,
            (r21 - r12) / scale,
        ]
    if r11 > r22:
        scale = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        return [
            (r01 + r10) / scale,
            0.25 * scale,
            (r12 + r21) / scale,
            (r02 - r20) / scale,
        ]
    scale = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
    return [
        (r02 + r20) / scale,
        (r12 + r21) / scale,
        0.25 * scale,
        (r10 - r01) / scale,
    ]


def _directions(joint_type: str) -> dict[str, list[float]]:
    return {
        "RigidJointType": {},
        "RevoluteJointType": {"rotation_axis": [0.0, 0.0, 1.0]},
        "SliderJointType": {"slide_direction": [1.0, 0.0, 0.0]},
        "CylindricalJointType": {
            "rotation_axis": [0.0, 0.0, 1.0],
            "slide_direction": [0.0, 0.0, 1.0],
        },
        "PlanarJointType": {
            "normal_direction": [0.0, 0.0, 1.0],
            "primary_slide_direction": [1.0, 0.0, 0.0],
            "secondary_slide_direction": [0.0, 1.0, 0.0],
        },
        "PinSlotJointType": {
            "rotation_axis": [0.0, 0.0, 1.0],
            "slide_direction": [1.0, 0.0, 0.0],
        },
        "BallJointType": {
            "pitch_direction": [1.0, 0.0, 0.0],
            "yaw_direction": [0.0, 1.0, 0.0],
            "roll_direction": [0.0, 0.0, 1.0],
        },
    }[joint_type]


def _truth(joint_type: str) -> dict:
    return {
        "joint_id": f"{joint_type}_truth",
        "joint_type": joint_type,
        "joint_origin_body_a_cm": (
            None if joint_type == "RigidJointType" else list(ORIGIN)
        ),
        "motion_directions_body_a": _directions(joint_type),
        "body_b_to_body_a": {
            "translation_cm": list(TRUTH_TRANSLATION),
            "rotation_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
    }


def _prediction(truth: dict) -> dict:
    return {
        "joint_origin_body_a_cm": deepcopy(truth["joint_origin_body_a_cm"]),
        "motion_directions_body_a": deepcopy(truth["motion_directions_body_a"]),
        "body_b_to_body_a": deepcopy(truth["body_b_to_body_a"]),
    }


def _apply_delta(
    prediction: dict,
    rotation: list[list[float]],
    delta_translation: list[float],
) -> None:
    prediction["body_b_to_body_a"] = {
        "translation_cm": _add(
            _matvec(rotation, TRUTH_TRANSLATION), delta_translation
        ),
        "rotation_quaternion_xyzw": _matrix_to_quaternion(rotation),
    }


def _rotation_about_origin(
    rotation: list[list[float]], extra_translation: list[float] | None = None
) -> list[float]:
    result = _sub(ORIGIN, _matvec(rotation, ORIGIN))
    return _add(result, extra_translation or [0.0, 0.0, 0.0])


def _allowed_prediction(joint_type: str) -> dict:
    truth = _truth(joint_type)
    prediction = _prediction(truth)
    identity = _rotation([0.0, 0.0, 1.0], 0.0)
    around_z = _rotation([0.0, 0.0, 1.0], 0.7)
    if joint_type == "RigidJointType":
        _apply_delta(prediction, identity, [0.0, 0.0, 0.0])
    elif joint_type == "RevoluteJointType":
        _apply_delta(prediction, around_z, _rotation_about_origin(around_z))
    elif joint_type == "SliderJointType":
        _apply_delta(prediction, identity, [2.5, 0.0, 0.0])
    elif joint_type == "CylindricalJointType":
        _apply_delta(
            prediction,
            around_z,
            _rotation_about_origin(around_z, [0.0, 0.0, 2.5]),
        )
    elif joint_type == "PlanarJointType":
        _apply_delta(
            prediction,
            around_z,
            _rotation_about_origin(around_z, [2.5, -1.2, 0.0]),
        )
    elif joint_type == "PinSlotJointType":
        _apply_delta(
            prediction,
            around_z,
            _rotation_about_origin(around_z, [2.5, 0.0, 0.0]),
        )
    elif joint_type == "BallJointType":
        arbitrary = _rotation([1.0, 0.0, 0.0], 0.8)
        _apply_delta(
            prediction, arbitrary, _rotation_about_origin(arbitrary)
        )
    return prediction


@pytest.mark.parametrize("joint_type", JOINT_TYPES)
def test_allowed_joint_motion_has_zero_constraint_residual(
    joint_type: str,
) -> None:
    metrics = score_constraint_manifold_pose(
        _allowed_prediction(joint_type), _truth(joint_type), 10.0, 10.0
    )

    assert metrics["relative_translation_error_cm"] == pytest.approx(
        0.0, abs=1e-9
    )
    assert metrics["relative_rotation_error_deg"] == pytest.approx(
        0.0, abs=1e-6
    )
    assert metrics["metric_semantics"] == "joint_constraint_manifold_v1"


@pytest.mark.parametrize(
    ("joint_type", "forbidden_translation"),
    (
        ("RigidJointType", [0.0, 1.0, 0.0]),
        ("RevoluteJointType", [0.0, 0.0, 1.0]),
        ("SliderJointType", [0.0, 1.0, 0.0]),
        ("CylindricalJointType", [1.0, 0.0, 0.0]),
        ("PlanarJointType", [0.0, 0.0, 1.0]),
        ("PinSlotJointType", [0.0, 1.0, 0.0]),
        ("BallJointType", [1.0, 0.0, 0.0]),
    ),
)
def test_forbidden_translation_is_not_removed(
    joint_type: str, forbidden_translation: list[float]
) -> None:
    truth = _truth(joint_type)
    prediction = _prediction(truth)
    identity = _rotation([0.0, 0.0, 1.0], 0.0)
    _apply_delta(prediction, identity, forbidden_translation)

    metrics = score_constraint_manifold_pose(prediction, truth, 10.0, 10.0)

    assert metrics["relative_translation_error_cm"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("joint_type", "forbidden_axis"),
    (
        ("RigidJointType", [0.0, 0.0, 1.0]),
        ("RevoluteJointType", [1.0, 0.0, 0.0]),
        ("SliderJointType", [0.0, 0.0, 1.0]),
        ("CylindricalJointType", [1.0, 0.0, 0.0]),
        ("PlanarJointType", [1.0, 0.0, 0.0]),
        ("PinSlotJointType", [1.0, 0.0, 0.0]),
    ),
)
def test_forbidden_rotation_is_not_removed(
    joint_type: str, forbidden_axis: list[float]
) -> None:
    truth = _truth(joint_type)
    prediction = _prediction(truth)
    forbidden = _rotation(forbidden_axis, math.radians(20.0))
    _apply_delta(prediction, forbidden, _rotation_about_origin(forbidden))

    metrics = score_constraint_manifold_pose(prediction, truth, 10.0, 10.0)

    assert metrics["relative_rotation_error_deg"] > 10.0


@pytest.mark.parametrize(
    ("joint_type", "equivalent_origin"),
    (
        ("RevoluteJointType", [1.0, -2.0, 7.0]),
        ("SliderJointType", [8.0, -2.0, 0.5]),
        ("CylindricalJointType", [1.0, -2.0, 7.0]),
        ("PlanarJointType", [8.0, 4.0, 0.5]),
        ("PinSlotJointType", [8.0, -2.0, 0.5]),
    ),
)
def test_equivalent_line_or_plane_origin_is_not_penalized(
    joint_type: str, equivalent_origin: list[float]
) -> None:
    truth = _truth(joint_type)
    prediction = _prediction(truth)
    prediction["joint_origin_body_a_cm"] = equivalent_origin

    metrics = score_constraint_manifold_pose(prediction, truth, 10.0, 10.0)

    assert metrics["origin_error_cm"] == pytest.approx(0.0)


def test_ball_center_translation_remains_constrained() -> None:
    truth = _truth("BallJointType")
    prediction = _prediction(truth)
    prediction["joint_origin_body_a_cm"] = [2.0, -2.0, 0.5]

    metrics = score_constraint_manifold_pose(prediction, truth, 10.0, 10.0)

    assert metrics["origin_error_cm"] == pytest.approx(1.0)


def test_free_planar_basis_and_ball_frame_directions_are_not_scored() -> None:
    planar_truth = _truth("PlanarJointType")
    planar_prediction = _prediction(planar_truth)
    planar_prediction["motion_directions_body_a"]["primary_slide_direction"] = [
        0.0,
        1.0,
        0.0,
    ]
    planar_prediction["motion_directions_body_a"]["secondary_slide_direction"] = [
        -1.0,
        0.0,
        0.0,
    ]
    planar = score_constraint_manifold_pose(
        planar_prediction, planar_truth, 10.0, 10.0
    )

    ball_truth = _truth("BallJointType")
    ball_prediction = _prediction(ball_truth)
    ball_prediction["motion_directions_body_a"] = {
        "pitch_direction": [0.0, 1.0, 0.0],
        "yaw_direction": [0.0, 0.0, 1.0],
        "roll_direction": [1.0, 0.0, 0.0],
    }
    ball = score_constraint_manifold_pose(
        ball_prediction, ball_truth, 10.0, 10.0
    )

    assert planar["max_direction_error_deg"] == pytest.approx(0.0)
    assert planar["ignored_free_basis_direction_names"] == [
        "primary_slide_direction",
        "secondary_slide_direction",
    ]
    assert ball["max_direction_error_deg"] == pytest.approx(0.0)
    assert ball["ignored_free_basis_direction_names"] == [
        "pitch_direction",
        "roll_direction",
        "yaw_direction",
    ]
