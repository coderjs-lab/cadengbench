from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.cadengbench_a_gemini_batch import (
    extract_generate_content_response,
    generate_content_request,
    map_batch_results,
    request_key,
    verify_batch_input_manifest,
    write_batch_jsonl,
)
from pipeline.cadengbench_a_run_bundle import sha256_file
from tests.test_cadengbench_a_canonical_request import (
    PROMPT_DIR,
    make_item,
)
from pipeline.cadengbench_a_canonical_request import build_canonical_request


PROFILE = {
    "model_id": "gemini-fixture",
    "max_output_tokens": 65536,
    "supports_temperature": True,
    "thinking_level": "minimal",
}


def _canonical(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    item = make_item(tmp_path)
    return item, build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )


def test_generate_content_request_preserves_evidence_and_config(
    tmp_path: Path,
) -> None:
    item, canonical = _canonical(tmp_path)

    request = generate_content_request(
        canonical, PROFILE, asset_root=item
    )

    assert request["system_instruction"]["parts"][0]["text"] == (
        canonical["ordered_text"][0]["text"]
    )
    parts = request["contents"][0]["parts"]
    assert parts[0]["text"] == canonical["ordered_text"][1]["text"]
    assert len(parts[1:]) == len(canonical["ordered_images"])
    assert all("inline_data" in part for part in parts[1:])
    config = request["generation_config"]
    assert config["max_output_tokens"] == 2500
    assert config["temperature"] == 0
    assert config["thinking_config"]["thinking_level"] == "minimal"
    assert config["response_mime_type"] == "application/json"


def test_write_and_verify_batch_jsonl(tmp_path: Path) -> None:
    rows = [
        {"key": "a", "request": {"contents": []}},
        {"key": "b", "request": {"contents": []}},
    ]
    path = tmp_path / "batch_inputs" / "requests.jsonl"
    file_row = write_batch_jsonl(path, rows)
    manifest = {
        "input_file": file_row,
        "items": [{"key": "a"}, {"key": "b"}],
    }

    verify_batch_input_manifest(tmp_path, manifest)
    assert file_row["sha256"] == sha256_file(path)

    path.write_text(path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="byte mismatch"):
        verify_batch_input_manifest(tmp_path, manifest)


def test_batch_jsonl_rejects_duplicates_and_oversize(
    tmp_path: Path,
) -> None:
    duplicate = [
        {"key": "a", "request": {}},
        {"key": "a", "request": {}},
    ]
    with pytest.raises(ValueError, match="duplicate"):
        write_batch_jsonl(tmp_path / "dup.jsonl", duplicate)
    with pytest.raises(ValueError, match="exceeds"):
        write_batch_jsonl(
            tmp_path / "large.jsonl",
            [{"key": "a", "request": {"text": "x" * 100}}],
            maximum_bytes=20,
        )


def test_map_batch_results_is_order_independent_and_strict() -> None:
    rows = [{"key": "b"}, {"key": "a"}]
    mapped = map_batch_results(["a", "b"], rows)
    assert list(mapped) == ["b", "a"]
    with pytest.raises(ValueError, match="unexpected"):
        map_batch_results(["a"], [{"key": "x"}])
    with pytest.raises(ValueError, match="duplicate"):
        map_batch_results(["a"], [{"key": "a"}, {"key": "a"}])


def test_extract_generate_content_response_counts_thought_tokens() -> None:
    response = {
        "responseId": "response-1",
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"text": "{\"assembly_id\":"},
                        {"text": "\"joint_set_00001\"}"},
                    ]
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 20,
            "thoughtsTokenCount": 30,
            "totalTokenCount": 150,
        },
    }

    extracted = extract_generate_content_response(response)

    assert json.loads(extracted["raw_text"]) == {
        "assembly_id": "joint_set_00001"
    }
    assert extracted["provider_response_id"] == "response-1"
    assert extracted["status"] == "STOP"
    assert extracted["usage"]["billable_output_tokens"] == 50
    assert extracted["usage"]["reasoning_tokens"] == 30


def test_request_key_is_stable() -> None:
    assert request_key("joint_set_00001", "a" * 64) == (
        "joint_set_00001-aaaaaaaaaaaaaaaa"
    )
