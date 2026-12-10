"""Attempt-scoped export/import protocol for external annotation workers."""

from __future__ import annotations

from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from cadengbench.inference.pair import DurablePairError, validate_durable_pair
from cadengbench.inference.profile import profile_identities
from .config import PipelineConfig
from .functional_edit_prefilter import prefilter_functional_edit_v2
from .io import (
    atomic_write,
    canonical_json_bytes,
    read_json,
    relative_posix,
    sha256_file,
    utc_now,
    write_json,
)


ATTEMPT_ID = re.compile(r"^attempt_[0-9]{4,}$")
MAX_ANNOTATION_ATTEMPTS = 3

_OBSERVABILITY_ALIASES = {
    "usage": {
        "exposed": "recorded",
        "recorded": "recorded",
        "not_exposed": "not_exposed",
    },
    "tool_calls": {
        "fully_exposed_none_used": "recorded",
        "recorded": "recorded",
        "not_exposed": "not_exposed",
    },
    "exact_model_revision": {
        "pinned_at_server_startup": "recorded",
        "recorded": "recorded",
        "not_exposed": "not_exposed",
    },
    "decoder_parameters": {
        "fully_exposed": "recorded",
        "recorded": "recorded",
        "partially_exposed": "partially_exposed",
        "not_exposed": "not_exposed",
    },
}


def _canonical_observability(
    field: str, value: Any, *, default: str
) -> str:
    source = default if value is None else value
    if not isinstance(source, str) or source not in _OBSERVABILITY_ALIASES[field]:
        raise ValueError(f"unsupported {field} observability value: {source!r}")
    return _OBSERVABILITY_ALIASES[field][source]


def _strict_attempt_usage(metadata: dict[str, Any]) -> dict[str, Any]:
    source = metadata.get("usage")
    if source is None:
        return {
            "status": "not_exposed",
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }
    if not isinstance(source, dict):
        raise ValueError("annotation usage metadata must be an object or null")
    return {
        # Provider-specific cache/reasoning counters remain intact in immutable
        # metadata and pair-v2 evidence. The strict attempt projects the stable
        # cross-provider token contract without silently accepting new states.
        "status": _canonical_observability(
            "usage", source.get("status"), default="recorded"
        ),
        "input_tokens": source.get("input_tokens"),
        "output_tokens": source.get("output_tokens"),
        "total_tokens": source.get("total_tokens"),
    }


def _write_json_stable(path: Path, value: dict[str, Any]) -> None:
    if path.is_file():
        if read_json(path) != value:
            raise RuntimeError(f"immutable annotation JSON differs: {path}")
        return
    write_json(path, value)


def _write_bytes_stable(path: Path, value: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != value:
            raise RuntimeError(f"immutable annotation artifact differs: {path}")
        return
    atomic_write(path, value)


def _assert_unsealed(config: PipelineConfig, operation: str) -> None:
    if (
        config.is_completion_profile
        and (
            config.output_root
            / "governance"
            / "v2"
            / "completion_manifest.json"
        ).is_file()
    ):
        raise RuntimeError(
            f"dataset release is sealed; {operation} requires a new dataset version"
        )


def _digest_bytes(value: bytes, content_type: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "sha256": hashlib.sha256(value).hexdigest(),
        "bytes": len(value),
    }
    if content_type is not None:
        result["content_type"] = content_type
    return result


def _strict_attempt_v2(
    config: PipelineConfig,
    expected: dict[str, Any],
    metadata: dict[str, Any],
    immutable_response: Path,
) -> dict[str, Any]:
    bundle_path = config.repo_root / expected["bundle_path"]
    bundle = read_json(bundle_path)
    prompt_path = config.repo_root / bundle["prompt"]["path"]
    input_bytes = canonical_json_bytes(bundle["inputs"])
    decoding = metadata.get("decoding_parameters") or {}
    usage = _strict_attempt_usage(metadata)
    attempt = {
        "schema_version": "cadengbench-p.annotation-attempt.v2",
        "record_type": "strict_annotation_attempt",
        "attempt_id": metadata["attempt_id"],
        "item_id": expected["item_id"],
        "role_id": expected["role_id"],
        "provider": {
            "name": metadata["model_provider"],
            "api_revision": metadata.get("provider_api_revision", "multi_agent_v1"),
        },
        "model": {
            "id": metadata["model_id"],
            "revision": metadata["model_revision"],
        },
        "decoder": {
            "max_output_tokens": metadata["max_output_tokens"],
            "temperature": decoding.get("temperature")
            if isinstance(decoding.get("temperature"), (int, float))
            else None,
            "top_p": decoding.get("top_p")
            if isinstance(decoding.get("top_p"), (int, float))
            else None,
            "response_format": "json_schema",
            "stop": list(decoding.get("stop") or []),
        },
        "seed": {
            "status": "set" if metadata.get("seed") is not None else "not_supported",
            "value": metadata.get("seed"),
        },
        "token_limit": {
            "requested": metadata["max_output_tokens"],
            "enforced": bool(metadata.get("token_limit_enforced", False)),
        },
        "timestamps": {
            "submitted_at": metadata["started_at"],
            "started_at": metadata["started_at"],
            "completed_at": metadata["completed_at"],
        },
        "environment": {
            "digest": metadata["environment_digest"],
            "runtime": metadata.get("runtime", "multi_agent_v1"),
            "host_class": metadata.get("host_class", "local_worker"),
        },
        "retrieval": {
            "used": metadata["retrieval_used"],
            "snapshot_sha256": metadata["retrieval_snapshot_sha256"],
            "sources": [],
        },
        "prompt": _digest_bytes(prompt_path.read_bytes(), "text/plain"),
        "input": _digest_bytes(input_bytes, "application/json"),
        "request": _digest_bytes(bundle_path.read_bytes(), "application/json"),
        "response": _digest_bytes(immutable_response.read_bytes(), "application/json"),
        "output": {
            "digest": _digest_bytes(immutable_response.read_bytes(), "application/json"),
            "status": "complete",
            "content_type": "application/json",
        },
        "usage": usage,
        "exit": {"status": "completed", "code": 0, "error_type": None},
        "tool_calls": [],
        "provenance": {
            "parent_run_id": config.run_id,
            "attempt_sequence": metadata["attempt_number"],
            "input_item_sha256": sha256_file(
                config.output_root / "items" / expected["item_id"] / "item.json"
            ),
            "imported_legacy": False,
        },
        "observability": {
            "usage": usage["status"],
            "tool_calls": _canonical_observability(
                "tool_calls",
                metadata.get("tool_calls_observability"),
                default="not_exposed",
            ),
            "exact_model_revision": _canonical_observability(
                "exact_model_revision",
                metadata.get("exact_model_revision_observability"),
                default="not_exposed",
            ),
            "decoder_parameters": _canonical_observability(
                "decoder_parameters",
                metadata.get("decoder_observability"),
                default="partially_exposed",
            ),
        },
    }
    import jsonschema

    validator = jsonschema.Draft202012Validator(
        read_json(config.repo_root / "schemas" / "cadengbench_p_annotation_attempt_v2.schema.json")
    )
    errors = sorted(validator.iter_errors(attempt), key=lambda error: list(error.path))
    if errors:
        raise ValueError(
            "strict v2 annotation attempt is invalid: "
            + "; ".join(error.message for error in errors)
        )
    return attempt


def _phase_records(
    config: PipelineConfig,
    phase: str,
    *,
    item_ids: set[str] | None = None,
    role_ids: set[str] | None = None,
    skip_missing_bundle_indexes: bool = False,
) -> Any:
    if phase not in {"generator", "critic"}:
        raise ValueError("annotation phase must be generator or critic")
    for item in config.items:
        if item_ids is not None and item.item_id not in item_ids:
            continue
        index_path = (
            config.output_root / "items" / item.item_id / "annotations" / "bundle_index.json"
        )
        if not index_path.is_file():
            if skip_missing_bundle_indexes:
                continue
            raise FileNotFoundError(f"Missing annotation bundle index: {item.item_id}")
        index = read_json(index_path)
        entries = index["roles"] if phase == "generator" else index.get("critics", [])
        for entry in entries:
            if role_ids is not None and entry["role_id"] not in role_ids:
                continue
            output_key = (
                "candidate_output_path" if phase == "generator" else "critic_output_path"
            )
            bundle_path = config.repo_root / entry["bundle_path"]
            bundle = read_json(bundle_path)
            prompt = bundle.get("prompt") or {}
            output_schema = bundle.get("output_schema") or {}
            record = {
                "phase": phase,
                "item_id": item.item_id,
                "role_id": entry["role_id"],
                "bundle_id": entry["bundle_id"],
                "bundle_path": entry["bundle_path"],
                "bundle_sha256": sha256_file(bundle_path),
                "canonical_output_path": entry[output_key],
                "response_filename": f"{item.item_id}__{entry['role_id']}.json",
                "metadata_filename": f"{item.item_id}__{entry['role_id']}.meta.json",
            }
            prompt_path = prompt.get("path")
            prompt_sha256 = prompt.get("sha256")
            schema_path = output_schema.get("path")
            schema_sha256 = output_schema.get("sha256")
            if all(
                isinstance(value, str) and value
                for value in (
                    prompt_path,
                    prompt_sha256,
                    schema_path,
                    schema_sha256,
                )
            ):
                record.update(
                    {
                        "prompt_path": prompt_path,
                        "prompt_sha256": prompt_sha256,
                        "prompt_cache_key": f"sha256:{prompt_sha256}",
                        "output_schema_path": schema_path,
                        "output_schema_sha256": schema_sha256,
                        "batch_group_id": (
                            f"{phase}:{entry['role_id']}:{prompt_sha256}:{schema_sha256}"
                        ),
                    }
                )
            yield record


def export_annotation_requests(
    config: PipelineConfig,
    phase: str,
    *,
    item_ids: set[str] | None = None,
    role_ids: set[str] | None = None,
) -> Path:
    _assert_unsealed(config, "annotation export")
    output = config.output_root / "annotation_exchange" / f"{phase}_requests.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    temporary_path = Path(temporary.name)
    temporary.close()
    try:
        with temporary_path.open("wb") as handle:
            for record in _phase_records(
                config, phase, item_ids=item_ids, role_ids=role_ids
            ):
                handle.write(canonical_json_bytes(record))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return output


def _validate_response(
    config: PipelineConfig,
    phase: str,
    expected: dict[str, Any],
    response: dict[str, Any],
) -> None:
    bundle = read_json(config.repo_root / expected["bundle_path"])
    schema_record = bundle.get("output_schema") or {}
    schema_value = schema_record.get("path")
    expected_hash = schema_record.get("sha256")
    if not isinstance(schema_value, str) or not isinstance(expected_hash, str):
        raise ValueError(
            f"Frozen {phase} bundle lacks a hashed output schema for "
            f"{expected['item_id']}/{expected['role_id']}"
        )
    schema_path = (config.repo_root / schema_value).resolve()
    try:
        schema_path.relative_to(config.repo_root.resolve())
    except ValueError as exc:
        raise ValueError("Frozen annotation schema escapes the repository") from exc
    if not schema_path.is_file():
        raise FileNotFoundError(f"Frozen annotation schema is missing: {schema_path}")
    if sha256_file(schema_path) != expected_hash:
        raise RuntimeError(
            f"Frozen annotation schema changed after bundle creation: {schema_value}"
        )
    import jsonschema

    validator = jsonschema.Draft202012Validator(
        read_json(schema_path)
    )
    errors = sorted(validator.iter_errors(response), key=lambda error: list(error.path))
    identity_errors = []
    for key in ("bundle_id", "item_id", "role_id"):
        if response.get(key) != expected[key]:
            identity_errors.append(f"{key} mismatch")
    if errors or identity_errors:
        details = [error.message for error in errors] + identity_errors
        raise ValueError(
            f"Invalid {phase} response for {expected['item_id']}/{expected['role_id']}: "
            + "; ".join(details)
        )
    prefilter_errors = prefilter_functional_edit_v2(response, bundle)
    if prefilter_errors:
        raise ValueError(
            f"Functional-edit deterministic prefilter failed for "
            f"{expected['item_id']}/{expected['role_id']}: "
            + "; ".join(prefilter_errors)
        )


def _validate_metadata(metadata: dict[str, Any], *, allow_partial: bool) -> None:
    attempt_id = metadata.get("attempt_id")
    if not isinstance(attempt_id, str) or not ATTEMPT_ID.fullmatch(attempt_id):
        raise ValueError("metadata attempt_id must match attempt_[0-9]{4,}")
    attempt_number = metadata.get("attempt_number")
    if not isinstance(attempt_number, int) or attempt_number < 1:
        raise ValueError("metadata attempt_number must be a positive integer")
    if attempt_number > MAX_ANNOTATION_ATTEMPTS:
        raise ValueError(
            f"metadata attempt_number exceeds bounded maximum {MAX_ANNOTATION_ATTEMPTS}"
        )
    if attempt_id != f"attempt_{attempt_number:04d}":
        raise ValueError("metadata attempt_id must correspond exactly to attempt_number")
    required = (
        "model_provider",
        "model_id",
        "model_revision",
        "decoding_parameters",
        "seed",
        "max_output_tokens",
        "started_at",
        "completed_at",
        "environment_digest",
        "retrieval_used",
        "retrieval_snapshot_sha256",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError("annotation metadata is missing: " + ", ".join(missing))
    if not allow_partial:
        non_null = (
            "model_provider",
            "model_id",
            "model_revision",
            "decoding_parameters",
            "max_output_tokens",
            "started_at",
            "completed_at",
            "environment_digest",
        )
        unavailable = [key for key in non_null if metadata.get(key) is None]
        if unavailable:
            raise ValueError(
                "strict annotation provenance cannot be null: " + ", ".join(unavailable)
            )
    for key in ("model_provider", "model_id", "model_revision"):
        value = metadata.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{key} must be a non-empty string or null")
    decoding = metadata.get("decoding_parameters")
    if decoding is not None and not isinstance(decoding, dict):
        raise ValueError("decoding_parameters must be an object or null")
    seed = metadata.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer or null")
    max_tokens = metadata.get("max_output_tokens")
    if max_tokens is not None and (
        not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1
    ):
        raise ValueError("max_output_tokens must be a positive integer or null")
    digest = metadata.get("environment_digest")
    if digest is not None and (
        not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
    ):
        raise ValueError("environment_digest must be a SHA-256 hex digest")
    retrieval_used = metadata.get("retrieval_used")
    retrieval_digest = metadata.get("retrieval_snapshot_sha256")
    if retrieval_used is True and not (
        isinstance(retrieval_digest, str)
        and re.fullmatch(r"[a-f0-9]{64}", retrieval_digest)
    ):
        raise ValueError("retrieval use requires retrieval_snapshot_sha256")
    if retrieval_used is False and retrieval_digest is not None:
        raise ValueError("retrieval_snapshot_sha256 must be null when retrieval was not used")
    parsed_times = []
    for key in ("started_at", "completed_at"):
        value = metadata.get(key)
        if value is None:
            parsed_times.append(None)
            continue
        if not isinstance(value, str):
            raise ValueError(f"{key} must be an ISO-8601 date-time or null")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{key} must be an ISO-8601 date-time or null") from exc
        if parsed.tzinfo is None:
            raise ValueError(f"{key} must include a timezone")
        parsed_times.append(parsed)
    if all(parsed_times) and parsed_times[1] < parsed_times[0]:
        raise ValueError("completed_at precedes started_at")


def _validate_profile_identity(
    metadata: dict[str, Any], expected: dict[str, str] | None
) -> None:
    """Require local-production metadata to bind the profile that created it."""

    if expected is None:
        return
    for key in ("runtime_profile_sha256", "annotation_profile_sha256"):
        value = metadata.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
            raise ValueError(f"annotation metadata lacks a valid {key}")
    if metadata["annotation_profile_sha256"] != expected["annotation_profile_sha256"]:
        raise ValueError("annotation metadata belongs to a different annotation profile")


def _validated_provider_pair(
    inbox_path: Path,
    response_path: Path,
    response: dict[str, Any],
    metadata: dict[str, Any],
    expected: dict[str, Any],
) -> Path:
    pair_path = inbox_path / "pairs" / f"{response_path.stem}.pair.json"
    if not pair_path.is_file():
        raise FileNotFoundError(
            "production annotation lacks a durable provider pair: "
            f"{expected['item_id']}/{expected['role_id']}"
        )
    pair = read_json(pair_path)
    try:
        validate_durable_pair(pair)
    except DurablePairError as exc:
        raise ValueError(f"invalid durable provider pair: {pair_path}: {exc}") from exc
    if (
        pair.get("item_id") != expected["item_id"]
        or pair.get("role_id") != expected["role_id"]
        or pair.get("bundle_id") != expected["bundle_id"]
        or pair.get("response") != response
        or pair.get("metadata") != metadata
    ):
        raise ValueError(
            "durable provider pair conflicts with flat inference artifacts: "
            f"{expected['item_id']}/{expected['role_id']}"
        )
    return pair_path


def import_annotation_responses(
    config: PipelineConfig,
    phase: str,
    inbox: str | Path,
    *,
    allow_partial_provenance: bool = False,
    item_ids: set[str] | None = None,
    role_ids: set[str] | None = None,
    model_profile_path: str | Path | None = None,
) -> Path:
    _assert_unsealed(config, "annotation import")
    inbox_path = Path(inbox).resolve()
    if not inbox_path.is_dir():
        raise FileNotFoundError(f"Annotation inbox is not a directory: {inbox_path}")
    prevalidated = []
    expected_profile = (
        profile_identities(model_profile_path) if model_profile_path is not None else None
    )
    # Validate the complete batch and every destination before the first commit.
    expected_records = list(
        _phase_records(config, phase, item_ids=item_ids, role_ids=role_ids)
    )
    if not expected_records:
        raise ValueError("annotation selector matched no requests")
    for expected in expected_records:
        response_path = inbox_path / expected["response_filename"]
        metadata_path = inbox_path / expected["metadata_filename"]
        if not response_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"Missing response or metadata for {expected['item_id']}/{expected['role_id']}"
            )
    for expected in expected_records:
        response_path = inbox_path / expected["response_filename"]
        metadata_path = inbox_path / expected["metadata_filename"]
        response = read_json(response_path)
        metadata = read_json(metadata_path)
        _validate_response(config, phase, expected, response)
        _validate_metadata(metadata, allow_partial=allow_partial_provenance)
        _validate_profile_identity(metadata, expected_profile)
        pair_path = (
            _validated_provider_pair(
                inbox_path,
                response_path,
                response,
                metadata,
                expected,
            )
            if expected_profile is not None
            else None
        )
        # Build and validate the strict projection before any immutable attempt
        # file is committed. This keeps batch prevalidation genuinely atomic.
        strict_attempt = _strict_attempt_v2(
            config, expected, metadata, response_path
        )
        attempt_root = (
            config.output_root
            / "items"
            / expected["item_id"]
            / "annotations"
            / "attempts"
            / expected["role_id"]
            / metadata["attempt_id"]
        )
        attempts_parent = attempt_root.parent
        existing_numbers = sorted(
            int(path.name.removeprefix("attempt_"))
            for path in attempts_parent.glob("attempt_[0-9][0-9][0-9][0-9]*")
            if path.is_dir() and ATTEMPT_ID.fullmatch(path.name)
        )
        expected_attempt_number = (existing_numbers[-1] + 1) if existing_numbers else 1
        recovering_committed_attempt = bool(
            existing_numbers
            and metadata["attempt_number"] == existing_numbers[-1]
            and attempt_root.is_dir()
        )
        if not recovering_committed_attempt and metadata["attempt_number"] != expected_attempt_number:
            raise ValueError(
                f"annotation retry sequence for {expected['item_id']}/{expected['role_id']} "
                f"must use attempt_{expected_attempt_number:04d}"
            )
        import_record_path = (
            config.output_root
            / "items"
            / expected["item_id"]
            / "annotations"
            / "import_records"
            / f"{expected['role_id']}.json"
        )
        if import_record_path.is_file():
            current = read_json(import_record_path)
            required_current_attempt = (
                metadata["attempt_number"]
                if recovering_committed_attempt
                else expected_attempt_number - 1
            )
            if current.get("attempt_number") != required_current_attempt:
                raise RuntimeError(
                    f"current import record is not the latest attempt: "
                    f"{expected['item_id']}/{expected['role_id']}"
                )
            canonical = config.repo_root / current["canonical_output_path"]
            if (
                not canonical.is_file()
                or sha256_file(canonical) != current["canonical_output_sha256"]
            ):
                raise RuntimeError(
                    f"canonical annotation changed outside import protocol: "
                    f"{expected['item_id']}/{expected['role_id']}"
                )
            if recovering_committed_attempt:
                immutable_response = attempt_root / "raw_response.json"
                immutable_metadata = attempt_root / "metadata.json"
                attempt_v2_path = attempt_root / "attempt.v2.json"
                immutable_provider_pair = attempt_root / "provider_pair.v2.json"
                if (
                    current.get("bundle_id") != expected["bundle_id"]
                    or current.get("canonical_output_path") != expected["canonical_output_path"]
                    or not immutable_response.is_file()
                    or sha256_file(immutable_response) != sha256_file(response_path)
                    or not immutable_metadata.is_file()
                    or read_json(immutable_metadata) != metadata
                    or not attempt_v2_path.is_file()
                    or sha256_file(attempt_v2_path) != current.get("attempt_v2_sha256")
                    or (
                        pair_path is not None
                        and (
                            not immutable_provider_pair.is_file()
                            or sha256_file(immutable_provider_pair)
                            != current.get("provider_pair_sha256")
                            or sha256_file(immutable_provider_pair)
                            != sha256_file(pair_path)
                        )
                    )
                    or sha256_file(canonical) != sha256_file(response_path)
                ):
                    raise RuntimeError(
                        "existing annotation attempt differs from retry inbox: "
                        f"{expected['item_id']}/{expected['role_id']}"
                    )
        elif existing_numbers and not recovering_committed_attempt:
            raise RuntimeError(
                f"attempt history exists without a current import record: "
                f"{expected['item_id']}/{expected['role_id']}"
            )
        if attempt_root.exists() and not recovering_committed_attempt:
            raise FileExistsError(f"Annotation attempt already exists: {attempt_root}")
        prevalidated.append(
            {
                "expected": expected,
                "response_sha256": sha256_file(response_path),
                "metadata_sha256": sha256_file(metadata_path),
                "provider_pair_sha256": (
                    sha256_file(pair_path) if pair_path is not None else None
                ),
                "recovering_committed_attempt": (
                    recovering_committed_attempt and import_record_path.is_file()
                ),
                "strict_attempt": strict_attempt,
            }
        )
    # Refuse a batch whose inbox changed between validation and commit.
    for record in prevalidated:
        expected = record["expected"]
        response_path = inbox_path / expected["response_filename"]
        metadata_path = inbox_path / expected["metadata_filename"]
        pair_path = inbox_path / "pairs" / f"{response_path.stem}.pair.json"
        if (
            sha256_file(response_path) != record["response_sha256"]
            or sha256_file(metadata_path) != record["metadata_sha256"]
            or (
                record["provider_pair_sha256"] is not None
                and (
                    not pair_path.is_file()
                    or sha256_file(pair_path) != record["provider_pair_sha256"]
                )
            )
        ):
            raise RuntimeError("Annotation inbox changed during prevalidation")
    attempt_ids = sorted(
        {
            read_json(inbox_path / record["expected"]["metadata_filename"])["attempt_id"]
            for record in prevalidated
        }
    )
    full_batch = item_ids is None and role_ids is None
    if full_batch and attempt_ids == ["attempt_0001"]:
        report_path = (
            config.output_root / "annotation_exchange" / f"{phase}_import_event.full.json"
        )
    else:
        selector_parts = (
            ["full", *attempt_ids]
            if full_batch
            else [
                *(sorted(item_ids) if item_ids else ["all-items"]),
                *(sorted(role_ids) if role_ids else ["all-roles"]),
                str(prevalidated[0]["expected"]["phase"]),
                *attempt_ids,
            ]
        )
        selector = "__".join(selector_parts)
        if len(selector) > 180:
            digest = hashlib.sha256(
                canonical_json_bytes({"selector_parts": selector_parts})
            ).hexdigest()[:16]
            selector = (
                f"subset-{len(item_ids or ())}__roles-{len(role_ids or ())}"
                f"__{attempt_ids[-1]}__{digest}"
            )
        report_path = (
            config.output_root
            / "annotation_exchange"
            / "events"
            / f"{phase}__{selector}.json"
        )
    if report_path.is_file():
        if not all(
            record["recovering_committed_attempt"] for record in prevalidated
        ):
            raise FileExistsError(
                f"annotation import event already exists: {report_path}"
            )
        existing_report = read_json(report_path)
        existing_records = existing_report.get("records") or []
        expected_identities = {
            (record["expected"]["item_id"], record["expected"]["role_id"])
            for record in prevalidated
        }
        observed_identities = {
            (record.get("item_id"), record.get("role_id"))
            for record in existing_records
            if isinstance(record, dict)
        }
        if (
            existing_report.get("phase") != phase
            or existing_report.get("response_count") != len(prevalidated)
            or observed_identities != expected_identities
        ):
            raise RuntimeError(
                f"existing annotation import event differs: {report_path}"
            )
        for record in existing_records:
            import_path = config.repo_root / record["import_record_path"]
            if (
                not import_path.is_file()
                or sha256_file(import_path) != record["import_record_sha256"]
            ):
                raise RuntimeError(
                    f"existing annotation import event evidence changed: {report_path}"
                )
        rebuild_annotation_import_report(config, phase)
        return report_path
    imported = []
    for prevalidated_record in prevalidated:
        expected = prevalidated_record["expected"]
        response_path = inbox_path / expected["response_filename"]
        metadata_path = inbox_path / expected["metadata_filename"]
        metadata = read_json(metadata_path)
        item_root = config.output_root / "items" / expected["item_id"]
        attempt_root = (
            item_root
            / "annotations"
            / "attempts"
            / expected["role_id"]
            / metadata["attempt_id"]
        )
        import_record_path = (
            item_root / "annotations" / "import_records" / f"{expected['role_id']}.json"
        )
        if prevalidated_record["recovering_committed_attempt"]:
            imported.append(
                {
                    "item_id": expected["item_id"],
                    "role_id": expected["role_id"],
                    "import_record_path": relative_posix(import_record_path, config.repo_root),
                    "import_record_sha256": sha256_file(import_record_path),
                }
            )
            continue
        immutable_response = attempt_root / "raw_response.json"
        immutable_metadata = attempt_root / "metadata.json"
        provider_pair_path = inbox_path / "pairs" / f"{response_path.stem}.pair.json"
        immutable_provider_pair = attempt_root / "provider_pair.v2.json"
        _write_bytes_stable(immutable_response, response_path.read_bytes())
        _write_json_stable(immutable_metadata, metadata)
        if prevalidated_record["provider_pair_sha256"] is not None:
            _write_bytes_stable(immutable_provider_pair, provider_pair_path.read_bytes())
        attempt_v2 = prevalidated_record["strict_attempt"]
        attempt_v2_path = attempt_root / "attempt.v2.json"
        _write_json_stable(attempt_v2_path, attempt_v2)
        canonical_output = config.repo_root / expected["canonical_output_path"]
        _write_bytes_stable(canonical_output, response_path.read_bytes())
        import_record = {
            "schema_version": "cadengbench-p.annotation-import.v1",
            "phase": phase,
            "item_id": expected["item_id"],
            "role_id": expected["role_id"],
            "bundle_id": expected["bundle_id"],
            "bundle_path": expected["bundle_path"],
            "bundle_sha256": expected["bundle_sha256"],
            "attempt_id": metadata["attempt_id"],
            "attempt_number": metadata["attempt_number"],
            "immutable_raw_response_path": relative_posix(
                immutable_response, config.repo_root
            ),
            "raw_response_sha256": sha256_file(immutable_response),
            "metadata_path": relative_posix(immutable_metadata, config.repo_root),
            "metadata_sha256": sha256_file(immutable_metadata),
            "attempt_v2_path": relative_posix(attempt_v2_path, config.repo_root),
            "attempt_v2_sha256": sha256_file(attempt_v2_path),
            "provider_pair_path": (
                relative_posix(immutable_provider_pair, config.repo_root)
                if prevalidated_record["provider_pair_sha256"] is not None
                else None
            ),
            "provider_pair_sha256": prevalidated_record[
                "provider_pair_sha256"
            ],
            "canonical_output_path": expected["canonical_output_path"],
            "canonical_output_sha256": sha256_file(canonical_output),
            "provenance_complete": not allow_partial_provenance,
            "imported_at": utc_now(),
            "metadata": metadata,
            "runtime_profile_sha256": metadata.get("runtime_profile_sha256"),
            "annotation_profile_sha256": metadata.get(
                "annotation_profile_sha256"
            ),
        }
        write_json(import_record_path, import_record)
        imported.append(
            {
                "item_id": expected["item_id"],
                "role_id": expected["role_id"],
                "import_record_path": relative_posix(import_record_path, config.repo_root),
                "import_record_sha256": sha256_file(import_record_path),
            }
        )
    report = {
        "schema_version": "cadengbench-p.annotation-import-report.v1",
        "phase": phase,
        "imported_at": utc_now(),
        "response_count": len(imported),
        "allow_partial_provenance": allow_partial_provenance,
        "item_selector": sorted(item_ids) if item_ids is not None else None,
        "role_selector": sorted(role_ids) if role_ids is not None else None,
        "records": imported,
    }
    write_json(report_path, report)
    rebuild_annotation_import_report(config, phase)
    return report_path


def rebuild_annotation_import_report(config: PipelineConfig, phase: str) -> Path:
    _assert_unsealed(config, "annotation import-report rebuild")
    records = []
    incomplete = False
    expected_records = list(
        _phase_records(config, phase, skip_missing_bundle_indexes=True)
    )
    for expected in expected_records:
        path = (
            config.output_root
            / "items"
            / expected["item_id"]
            / "annotations"
            / "import_records"
            / f"{expected['role_id']}.json"
        )
        if not path.is_file():
            continue
        value = read_json(path)
        incomplete = incomplete or value.get("provenance_complete") is not True
        records.append(
            {
                "item_id": expected["item_id"],
                "role_id": expected["role_id"],
                "attempt_id": value["attempt_id"],
                "attempt_number": value["attempt_number"],
                "import_record_path": relative_posix(path, config.repo_root),
                "import_record_sha256": sha256_file(path),
            }
        )
    report = {
        "schema_version": "cadengbench-p.annotation-import-report.v1",
        "phase": phase,
        "response_count": len(records),
        "expected_response_count": len(expected_records),
        "allow_partial_provenance": incomplete,
        "complete": len(records) == len(expected_records),
        "records": records,
    }
    path = config.output_root / "annotation_exchange" / f"{phase}_import_report.json"
    write_json(path, report)
    return path
