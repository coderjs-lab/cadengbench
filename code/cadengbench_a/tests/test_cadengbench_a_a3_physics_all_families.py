from __future__ import annotations

import pytest

from pipeline.cadengbench_a_a3_ball import run_ball_fixture
from pipeline.cadengbench_a_a3_compound import (
    run_compound_fixture,
    write_compound_fixture_urdf,
)
from pipeline.cadengbench_a_a3_pybullet import (
    run_direct_fixture,
    write_direct_fixture_urdf,
)


def test_all_seven_joint_family_adapters_execute_in_pybullet(
    tmp_path,
) -> None:
    pytest.importorskip("pybullet")
    direct = {
        "RigidJointType": [0.0, 0.0, 1.0],
        "RevoluteJointType": [0.0, 0.0, 1.0],
        "SliderJointType": [1.0, 0.0, 0.0],
    }
    for joint_type, axis in direct.items():
        metadata = write_direct_fixture_urdf(
            joint_type, axis, tmp_path / f"{joint_type}.urdf"
        )
        result = run_direct_fixture(
            metadata["path"], joint_type, axis, steps=60
        )
        assert result["status"] == "passed", (joint_type, result)

    compound = {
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
    }
    for joint_type, directions in compound.items():
        metadata = write_compound_fixture_urdf(
            joint_type,
            directions,
            tmp_path / f"{joint_type}.urdf",
        )
        result = run_compound_fixture(
            metadata["path"], joint_type, directions, steps=60
        )
        assert result["status"] == "passed", (joint_type, result)

    ball = run_ball_fixture(
        {
            "pitch_direction": [1.0, 0.0, 0.0],
            "yaw_direction": [0.0, 1.0, 0.0],
            "roll_direction": [0.0, 0.0, 1.0],
        },
        steps=60,
    )
    assert ball["status"] == "passed", ball
