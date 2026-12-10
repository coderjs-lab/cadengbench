from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.cadengbench_a_anthropic_batch import (
    BATCH_DISCOUNT_FACTOR,
    batch_actual_cost,
    chunk_batch_entries,
    import_batch_item,
    make_batch_entry,
    map_batch_results,
    verify_batch_input_manifest,
    write_batch_chunks,
)
from pipeline.cadengbench_a_canonical_request import build_canonical_request
from tests.test_cadengbench_a_canonical_request import PROMPT_DIR, make_item


PROFILE = {
    "provider": "anthropic",
    "adapter_id": "anthropic_messages_v1",
    "model_id": "fixture-model",
    "input_price_usd_per_million_tokens": 3.0,
    "output_price_usd_per_million_tokens": 15.0,
}


def _entry(assembly_id: str, fingerprint: str) -> dict[str, object]:
    return make_batch_entry(
        assembly_id,
        fingerprint,
        {
            "model": "fixture-model",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "fixture"}],
        },
    )


def _prediction(assembly_id: str) -> dict[str, object]:
    return {
        "assembly_id": assembly_id,
        "ranked_hypotheses": [
            {
                "rank": 1,
                "joint_type": "RigidJointType",
                "body_a_candidate_id": "body_a_face_0001",
                "body_b_candidate_id": "body_b_face_0001",
                "confidence": 0.8,
            }
        ],
        "abstention": None,
    }


def test_anthropic_batch_chunks_are_deterministic(tmp_path: Path) -> None:
    entries = [
        _entry("joint_set_00001", "a" * 64),
        _entry("joint_set_00002", "b" * 64),
        _entry("joint_set_00003", "c" * 64),
    ]
    chunks = chunk_batch_entries(entries, maximum_requests=2)
    rows = write_batch_chunks(tmp_path / "batch_inputs", chunks)

    assert [len(chunk) for chunk in chunks] == [2, 1]
    assert rows[0]["custom_ids"] == [
        entries[0]["custom_id"],
        entries[1]["custom_id"],
    ]
    assert json.loads(
        (tmp_path / "batch_inputs" / "chunk_0001.json").read_text()
    ) == entries[:2]


def test_anthropic_batch_rejects_duplicate_ids_and_oversize_entry() -> None:
    entry = _entry("joint_set_00001", "a" * 64)
    with pytest.raises(ValueError, match="duplicate Anthropic"):
        chunk_batch_entries([entry, entry])
    with pytest.raises(ValueError, match="exceeds chunk byte limit"):
        chunk_batch_entries([entry], maximum_bytes=10)


def test_anthropic_results_map_by_custom_id_not_order() -> None:
    first = _entry("joint_set_00001", "a" * 64)["custom_id"]
    second = _entry("joint_set_00002", "b" * 64)["custom_id"]
    mapped = map_batch_results(
        [first, second],
        [
            {"custom_id": second, "result": {"type": "succeeded"}},
            {"custom_id": first, "result": {"type": "expired"}},
        ],
    )

    assert list(mapped) == [second, first]
    assert mapped[first]["result"]["type"] == "expired"


def test_anthropic_results_reject_unknown_and_duplicate_ids() -> None:
    identifier = _entry("joint_set_00001", "a" * 64)["custom_id"]
    with pytest.raises(ValueError, match="unexpected Anthropic"):
        map_batch_results(
            [identifier],
            [{"custom_id": "unexpected", "result": {"type": "errored"}}],
        )
    with pytest.raises(ValueError, match="duplicate Anthropic"):
        map_batch_results(
            [identifier],
            [
                {"custom_id": identifier, "result": {"type": "errored"}},
                {"custom_id": identifier, "result": {"type": "expired"}},
            ],
        )


def test_anthropic_batch_cost_is_half_standard_cost() -> None:
    usage = {
        "input_tokens": 1000,
        "output_tokens": 200,
        "reasoning_tokens": 0,
        "total_tokens": 1200,
    }
    standard = (1000 * 3.0 + 200 * 15.0) / 1_000_000

    assert BATCH_DISCOUNT_FACTOR == 0.5
    assert batch_actual_cost(usage, PROFILE) == pytest.approx(standard * 0.5)


def test_anthropic_success_import_uses_strict_parser(
    tmp_path: Path,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    wrapper = {
        "custom_id": "fixture",
        "result": {
            "type": "succeeded",
            "message": {
                "id": "msg_fixture",
                "type": "message",
                "role": "assistant",
                "model": "fixture-model",
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            _prediction(canonical["assembly_id"])
                        ),
                    }
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            },
        },
    }
    output_dir = tmp_path / "run" / "items" / canonical["assembly_id"]
    result = import_batch_item(
        output_dir,
        canonical,
        PROFILE,
        wrapper,
        batch_id="msgbatch_fixture",
        batch_turnaround_seconds=20.0,
    )

    assert result["strict_first_pass_valid"] is True
    assert result["status"] == "end_turn"
    assert result["execution_mode"] == "anthropic_message_batch"
    assert result["estimated_cost_usd"] == pytest.approx(0.000525)


@pytest.mark.parametrize("result_type", ["errored", "canceled", "expired"])
def test_anthropic_non_success_results_are_explicit_failures(
    tmp_path: Path,
    result_type: str,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    output_dir = tmp_path / result_type / canonical["assembly_id"]
    result = import_batch_item(
        output_dir,
        canonical,
        PROFILE,
        {
            "custom_id": "fixture",
            "result": {
                "type": result_type,
                "error": {"type": "fixture", "message": "fixture"},
            },
        },
        batch_id="msgbatch_fixture",
        batch_turnaround_seconds=20.0,
    )

    assert result["status"] == f"batch_error:{result_type}"
    assert result["strict_first_pass_valid"] is False
    assert not (output_dir / "parsed_prediction.json").exists()


def test_anthropic_batch_manifest_detects_tampering(tmp_path: Path) -> None:
    entries = [
        _entry("joint_set_00001", "a" * 64),
        _entry("joint_set_00002", "b" * 64),
    ]
    rows = write_batch_chunks(
        tmp_path / "batch_inputs", chunk_batch_entries(entries)
    )
    manifest = {
        "items": [
            {"custom_id": entry["custom_id"]} for entry in entries
        ],
        "chunks": rows,
    }
    verify_batch_input_manifest(tmp_path, manifest)

    path = tmp_path / "batch_inputs" / rows[0]["relative_path"]
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="byte mismatch"):
        verify_batch_input_manifest(tmp_path, manifest)
