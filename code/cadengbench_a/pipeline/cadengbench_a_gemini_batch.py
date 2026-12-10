from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
from pathlib import Path
from typing import Any

from pipeline.cadengbench_a_benchmark_runner import (
    actual_item_cost,
    estimate_maximum_item_cost,
)
from pipeline.cadengbench_a_output_parser import parse_model_output
from pipeline.cadengbench_a_run_bundle import sha256_file, write_json_once
from providers.gemini_interactions import (
    GeminiInteractionsAdapter,
    gemini_structured_output_schema,
)


BATCH_DISCOUNT_FACTOR = 0.5
GEMINI_BATCH_FILE_LIMIT_BYTES = 2_000_000_000
DEFAULT_BATCH_FILE_LIMIT_BYTES = 1_800_000_000
TERMINAL_BATCH_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


def compact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def content_hash(value: dict[str, Any]) -> str:
    return hashlib.sha256(compact_json(value).encode("utf-8")).hexdigest()


def request_key(assembly_id: str, request_fingerprint: str) -> str:
    return f"{assembly_id}-{request_fingerprint[:16]}"


def generate_content_request(
    canonical_request: dict[str, Any],
    profile: dict[str, Any],
    *,
    asset_root: Path,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [
        {"text": canonical_request["ordered_text"][1]["text"]}
    ]
    for image in canonical_request["ordered_images"]:
        path = asset_root / image["relative_path"]
        parts.append(
            {
                "inline_data": {
                    "mime_type": (
                        mimetypes.guess_type(path.name)[0]
                        or "application/octet-stream"
                    ),
                    "data": base64.b64encode(path.read_bytes()).decode("ascii"),
                }
            }
        )
    generation_config: dict[str, Any] = {
        "max_output_tokens": canonical_request["inference_policy"][
            "max_output_tokens"
        ],
        "response_mime_type": "application/json",
        "response_json_schema": gemini_structured_output_schema(
            canonical_request["output_schema"]
        ),
    }
    if profile.get("supports_temperature", True):
        generation_config["temperature"] = canonical_request[
            "inference_policy"
        ]["temperature"]
    thinking_level = profile.get("thinking_level")
    if thinking_level is not None:
        if thinking_level not in {"minimal", "low", "medium", "high"}:
            raise ValueError(
                f"unsupported Gemini thinking_level: {thinking_level}"
            )
        generation_config["thinking_config"] = {
            "thinking_level": thinking_level
        }
    return {
        "system_instruction": {
            "parts": [
                {"text": canonical_request["ordered_text"][0]["text"]}
            ]
        },
        "contents": [{"role": "user", "parts": parts}],
        "generation_config": generation_config,
    }


def make_batch_row(
    canonical_request: dict[str, Any],
    profile: dict[str, Any],
    *,
    asset_root: Path,
) -> dict[str, Any]:
    return {
        "key": request_key(
            canonical_request["assembly_id"],
            canonical_request["request_fingerprint"],
        ),
        "request": generate_content_request(
            canonical_request,
            profile,
            asset_root=asset_root,
        ),
    }


def write_batch_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    maximum_bytes: int = DEFAULT_BATCH_FILE_LIMIT_BYTES,
) -> dict[str, Any]:
    if maximum_bytes <= 0 or maximum_bytes > GEMINI_BATCH_FILE_LIMIT_BYTES:
        raise ValueError("Gemini batch file byte limit is invalid")
    seen: set[str] = set()
    encoded_rows: list[bytes] = []
    for row in rows:
        key = str(row.get("key") or "")
        if not key:
            raise ValueError("Gemini batch row is missing key")
        if key in seen:
            raise ValueError(f"duplicate Gemini batch key: {key}")
        seen.add(key)
        if not isinstance(row.get("request"), dict):
            raise ValueError(f"Gemini batch row {key} is missing request")
        encoded_rows.append(compact_json(row).encode("utf-8") + b"\n")
    payload = b"".join(encoded_rows)
    if len(payload) > maximum_bytes:
        raise ValueError("Gemini batch JSONL exceeds file byte limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"immutable Gemini batch input conflict: {path}")
    else:
        path.write_bytes(payload)
    return {
        "relative_path": path.name,
        "request_count": len(rows),
        "bytes": len(payload),
        "sha256": sha256_file(path),
        "keys": [row["key"] for row in rows],
    }


def verify_batch_input_manifest(
    run_dir: Path,
    batch_manifest: dict[str, Any],
) -> None:
    file_row = batch_manifest["input_file"]
    path = run_dir / "batch_inputs" / file_row["relative_path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != int(file_row["bytes"]):
        raise ValueError("Gemini batch input byte mismatch")
    if sha256_file(path) != file_row["sha256"]:
        raise ValueError("Gemini batch input hash mismatch")
    observed = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                observed.append(str(json.loads(line).get("key") or ""))
    expected = [item["key"] for item in batch_manifest["items"]]
    if observed != expected:
        raise ValueError("Gemini batch keys differ from manifest order")


def map_batch_results(
    expected_keys: list[str],
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    expected = set(expected_keys)
    if len(expected) != len(expected_keys):
        raise ValueError("expected Gemini batch keys are not unique")
    mapped: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get("key") or "")
        if key not in expected:
            raise ValueError(f"unexpected Gemini batch key: {key}")
        if key in mapped:
            raise ValueError(f"duplicate Gemini batch result: {key}")
        mapped[key] = row
    return mapped


def batch_maximum_cost(
    canonical_request: dict[str, Any],
    profile: dict[str, Any],
    *,
    estimated_input_tokens: int,
) -> float | None:
    standard = estimate_maximum_item_cost(
        canonical_request,
        profile,
        estimated_input_tokens=estimated_input_tokens,
    )
    return None if standard is None else standard * BATCH_DISCOUNT_FACTOR


def batch_actual_cost(
    usage: dict[str, int],
    profile: dict[str, Any],
) -> float | None:
    standard = actual_item_cost(usage, profile)
    return None if standard is None else standard * BATCH_DISCOUNT_FACTOR


def extract_generate_content_response(
    response: dict[str, Any],
) -> dict[str, Any]:
    candidates = response.get("candidates") or []
    parts = (
        ((candidates[0].get("content") or {}).get("parts") or [])
        if candidates
        else []
    )
    raw_text = "".join(
        str(part.get("text") or "")
        for part in parts
        if isinstance(part, dict)
    )
    usage_payload = response.get("usageMetadata") or response.get(
        "usage_metadata"
    ) or {}
    input_tokens = int(
        usage_payload.get("promptTokenCount")
        or usage_payload.get("prompt_token_count")
        or 0
    )
    output_tokens = int(
        usage_payload.get("candidatesTokenCount")
        or usage_payload.get("candidates_token_count")
        or 0
    )
    reasoning_tokens = int(
        usage_payload.get("thoughtsTokenCount")
        or usage_payload.get("thoughts_token_count")
        or 0
    )
    total_tokens = int(
        usage_payload.get("totalTokenCount")
        or usage_payload.get("total_token_count")
        or input_tokens + output_tokens + reasoning_tokens
    )
    finish_reason = (
        str(candidates[0].get("finishReason") or "")
        if candidates
        else ""
    )
    return {
        "raw_text": raw_text,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "billable_output_tokens": output_tokens + reasoning_tokens,
            "total_tokens": total_tokens,
        },
        "provider_response_id": response.get("responseId")
        or response.get("response_id"),
        "status": finish_reason or "completed",
    }


def import_batch_item(
    item_output: Path,
    canonical_request: dict[str, Any],
    profile: dict[str, Any],
    batch_result: dict[str, Any] | None,
    *,
    batch_id: str,
    batch_turnaround_seconds: float | None,
) -> dict[str, Any]:
    adapter = GeminiInteractionsAdapter()
    if batch_result is None:
        provider_payload: dict[str, Any] = {
            "key": request_key(
                canonical_request["assembly_id"],
                canonical_request["request_fingerprint"],
            ),
            "error": {"message": "No result was returned for this request."},
        }
        extracted = {
            "raw_text": "",
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "billable_output_tokens": 0,
                "total_tokens": 0,
            },
            "provider_response_id": None,
            "status": "batch_error:missing",
        }
    else:
        provider_payload = batch_result
        response = batch_result.get("response")
        if isinstance(response, dict):
            extracted = extract_generate_content_response(response)
        else:
            extracted = {
                "raw_text": "",
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": 0,
                    "billable_output_tokens": 0,
                    "total_tokens": 0,
                },
                "provider_response_id": None,
                "status": "batch_error:provider",
            }
    raw_text = str(extracted["raw_text"])
    usage = dict(extracted["usage"])
    write_json_once(item_output / "provider_response.json", provider_payload)
    raw_path = item_output / "raw_response.txt"
    if raw_path.exists():
        if raw_path.read_text(encoding="utf-8") != raw_text:
            raise RuntimeError(
                f"immutable Gemini batch response conflict: {raw_path}"
            )
    else:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(raw_text, encoding="utf-8")
    prediction, parser_report = parse_model_output(
        raw_text, canonical_request["output_schema"]
    )
    parser_report.update(
        {
            "assembly_id": canonical_request["assembly_id"],
            "adapter_id": adapter.adapter_id,
            "execution_mode": "gemini_generate_content_batch",
            "batch_id": batch_id,
        }
    )
    write_json_once(item_output / "parser_report.json", parser_report)
    if prediction is not None:
        write_json_once(item_output / "parsed_prediction.json", prediction)
    result = {
        "schema": "cadengbench_a_provider_neutral_item_result_v1",
        "assembly_id": canonical_request["assembly_id"],
        "partition": canonical_request["partition"],
        "request_fingerprint": canonical_request["request_fingerprint"],
        "adapter_id": adapter.adapter_id,
        "model_id": profile["model_id"],
        "provider_response_id": extracted["provider_response_id"],
        "status": extracted["status"],
        "execution_mode": "gemini_generate_content_batch",
        "batch_id": batch_id,
        "transport_attempts": 1,
        "semantic_retries": 0,
        "strict_first_pass_valid": parser_report["strict_first_pass_valid"],
        "recovered_valid": parser_report["recovered_valid"],
        "usage": usage,
        "estimated_cost_usd": batch_actual_cost(usage, profile),
        "latency_seconds": 0.0,
        "batch_turnaround_seconds": batch_turnaround_seconds,
        "ground_truth_accessed": False,
    }
    write_json_once(item_output / "result.json", result)
    return result
