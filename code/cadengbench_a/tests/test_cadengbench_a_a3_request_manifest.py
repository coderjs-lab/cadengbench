from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.build_cadengbench_a_a3_request_manifest import (
    build_manifest,
    classify_a1_for_a3,
)

ASSEMBLY_ROOT = Path(__file__).resolve().parents[1]


def _prediction(*, abstention=None, hypotheses=None):
    return {
        "assembly_id": "joint_set_00001",
        "abstention": abstention,
        "ranked_hypotheses": hypotheses or [],
    }


def test_a3_route_requires_strict_nonabstaining_unique_rank1() -> None:
    valid = classify_a1_for_a3(
        {"strict_first_pass_valid": True},
        _prediction(
            hypotheses=[
                {
                    "rank": 1,
                    "joint_type": "RevoluteJointType",
                }
            ]
        ),
    )
    assert valid == {
        "requested": True,
        "reason": "requested_strict_nonabstaining_rank1",
        "selected_joint_type": "RevoluteJointType",
    }
    assert classify_a1_for_a3(
        {"strict_first_pass_valid": False}, None
    )["reason"] == "not_requested_invalid_a1"
    assert classify_a1_for_a3(
        {"strict_first_pass_valid": True},
        _prediction(abstention={"reason_code": "insufficient_geometry"}),
    )["reason"] == "not_requested_a1_abstention"
    assert classify_a1_for_a3(
        {"strict_first_pass_valid": True},
        _prediction(hypotheses=[{"rank": 2}]),
    )["reason"] == "not_requested_missing_unique_rank1"
    unregistered = classify_a1_for_a3(
        {"strict_first_pass_valid": True},
        _prediction(
            hypotheses=[
                {
                    "rank": 1,
                    "joint_type": "RevoluteJointType",
                    "body_a_candidate_id": "body_a_face_0001",
                    "body_b_candidate_id": "body_b_face_9999",
                }
            ]
        ),
        {"body_a_face_0001", "body_b_face_0002"},
    )
    assert unregistered == {
        "requested": False,
        "reason": "not_requested_unregistered_rank1_candidate",
        "unregistered_candidate_ids": ["body_b_face_9999"],
    }


def test_a3_manifest_records_label_free_population_and_coverage() -> None:
    source = {
        "dataset_snapshot": "cadengbench_a_core150_v1",
        "partition": "development",
        "item_order": ["a", "b"],
    }
    routing = [
        {
            "assembly_id": "a",
            "requested": True,
            "reason": "requested_strict_nonabstaining_rank1",
            "selected_joint_type": "SliderJointType",
        },
        {
            "assembly_id": "b",
            "requested": False,
            "reason": "not_requested_invalid_a1",
        },
    ]
    manifest, report = build_manifest(
        source_manifest=source,
        source_manifest_sha256="a1-manifest",
        a1_bundle_manifest_sha256="a1-bundle",
        requested_ids=["a"],
        routing=routing,
        created_on="2026-07-26",
    )
    assert manifest["item_order"] == ["a"]
    assert manifest["request_population_policy"][
        "known_positive_labels_accessed"
    ] is False
    assert manifest["request_population_policy"][
        "prompt_visible_rank1_candidates_required"
    ] is True
    assert report["a3_request_coverage"] == 0.5
    assert report["selected_joint_type_counts"] == {
        "SliderJointType": 1
    }
