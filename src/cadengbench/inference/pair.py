"""Integrity checks for durable local-inference response pairs."""

from __future__ import annotations

from typing import Any, Mapping

from cadengbench.selection.model import sha256_json


PAIR_SCHEMA_VERSION = "cadengbench-p.local-inference-pair.v2"


class DurablePairError(ValueError):
    """Raised when a durable inference pair is incomplete or has been altered."""


def build_durable_pair(
    *,
    item_id: str,
    role_id: str,
    bundle_id: str,
    provider_attempts: list[dict[str, Any]],
    provider_raw_response: Mapping[str, Any],
    parsed_response_before_normalization: Mapping[str, Any],
    response: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Build and self-validate a v2 pair without dropping model-call artifacts."""

    provider_attempts_sha256 = sha256_json(provider_attempts)
    provider_raw_response_sha256 = sha256_json(provider_raw_response)
    parsed_before_sha256 = sha256_json(parsed_response_before_normalization)
    response_sha256 = sha256_json(response)
    transport_attempt_count = sum(
        len(value.get("transport_attempts", []))
        for value in provider_attempts
        if isinstance(value, Mapping)
        and isinstance(value.get("transport_attempts"), list)
    )
    durable_metadata = dict(metadata)
    durable_metadata["response_provenance"] = {
        "pair_schema_version": PAIR_SCHEMA_VERSION,
        "provider_attempt_count": len(provider_attempts),
        "transport_attempt_count": transport_attempt_count,
        "provider_attempts_sha256": provider_attempts_sha256,
        "provider_raw_response_sha256": provider_raw_response_sha256,
        "parsed_response_before_normalization_sha256": parsed_before_sha256,
        "canonical_response_sha256": response_sha256,
    }
    pair = {
        "schema_version": PAIR_SCHEMA_VERSION,
        "item_id": item_id,
        "role_id": role_id,
        "bundle_id": bundle_id,
        "provider_attempts_sha256": provider_attempts_sha256,
        "provider_attempts": provider_attempts,
        "provider_raw_response_sha256": provider_raw_response_sha256,
        "provider_raw_response": provider_raw_response,
        "parsed_response_before_normalization_sha256": parsed_before_sha256,
        "parsed_response_before_normalization": parsed_response_before_normalization,
        "response_sha256": response_sha256,
        "metadata_sha256": sha256_json(durable_metadata),
        "response": response,
        "metadata": durable_metadata,
    }
    validate_durable_pair(pair)
    return pair


def _require_mapping(pair: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = pair.get(key)
    if not isinstance(value, Mapping):
        raise DurablePairError(f"durable inference pair lacks mapping: {key}")
    return value


def _verify_digest(pair: Mapping[str, Any], value_key: str, digest_key: str) -> None:
    value = pair.get(value_key)
    observed = pair.get(digest_key)
    if not isinstance(observed, str) or observed != sha256_json(value):
        raise DurablePairError(f"durable inference pair digest mismatch: {value_key}")


def validate_durable_pair(pair: Mapping[str, Any]) -> None:
    """Validate the canonical output and the complete successful-call provenance."""

    if pair.get("schema_version") != PAIR_SCHEMA_VERSION:
        raise DurablePairError(
            "unsupported durable inference pair schema; legacy v1 pairs must be "
            "regenerated so provider and pre-normalization outputs are retained"
        )

    response = _require_mapping(pair, "response")
    metadata = _require_mapping(pair, "metadata")
    provider_response = _require_mapping(pair, "provider_raw_response")
    parsed_before = _require_mapping(pair, "parsed_response_before_normalization")
    attempts = pair.get("provider_attempts")
    if not isinstance(attempts, list) or not attempts:
        raise DurablePairError("durable inference pair lacks provider attempts")

    for value_key, digest_key in (
        ("response", "response_sha256"),
        ("metadata", "metadata_sha256"),
        ("provider_raw_response", "provider_raw_response_sha256"),
        (
            "parsed_response_before_normalization",
            "parsed_response_before_normalization_sha256",
        ),
        ("provider_attempts", "provider_attempts_sha256"),
    ):
        _verify_digest(pair, value_key, digest_key)

    identity = {
        "item_id": pair.get("item_id"),
        "role_id": pair.get("role_id"),
        "bundle_id": pair.get("bundle_id"),
    }
    if not all(isinstance(value, str) and value for value in identity.values()):
        raise DurablePairError("durable inference pair lacks a complete identity")
    for artifact_name, artifact in (
        ("response", response),
        ("parsed_response_before_normalization", parsed_before),
    ):
        for key, expected in identity.items():
            if artifact.get(key) != expected:
                raise DurablePairError(
                    f"durable inference pair {artifact_name} identity mismatch: {key}"
                )

    for index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping):
            raise DurablePairError(f"provider attempt {index} is not an object")
        if attempt.get("content_attempt_index") != index:
            raise DurablePairError(f"provider attempt index mismatch at {index}")
        request_sha256 = attempt.get("request_sha256")
        if (
            not isinstance(request_sha256, str)
            or len(request_sha256) != 64
            or any(character not in "0123456789abcdef" for character in request_sha256)
        ):
            raise DurablePairError(
                f"provider attempt {index} has an invalid request digest"
            )
        request_seed = attempt.get("request_seed")
        if (
            not isinstance(request_seed, int)
            or isinstance(request_seed, bool)
            or not 0 <= request_seed < 2**31
        ):
            raise DurablePairError(f"provider attempt {index} has an invalid seed")
        requested_max_output_tokens = attempt.get("requested_max_output_tokens")
        if (
            not isinstance(requested_max_output_tokens, int)
            or isinstance(requested_max_output_tokens, bool)
            or requested_max_output_tokens < 1
        ):
            raise DurablePairError(
                f"provider attempt {index} has an invalid output-token budget"
            )
        transport_attempts = attempt.get("transport_attempts")
        if not isinstance(transport_attempts, list) or not transport_attempts:
            raise DurablePairError(
                f"provider attempt {index} lacks transport-attempt provenance"
            )
        transport_retry_count = attempt.get("transport_retry_count")
        if (
            not isinstance(transport_retry_count, int)
            or isinstance(transport_retry_count, bool)
            or transport_retry_count != len(transport_attempts) - 1
        ):
            raise DurablePairError(
                f"provider attempt {index} has inconsistent transport retry count"
            )
        for transport_index, transport_attempt in enumerate(transport_attempts):
            if not isinstance(transport_attempt, Mapping):
                raise DurablePairError(
                    f"provider attempt {index} transport attempt {transport_index} is not an object"
                )
            if transport_attempt.get("transport_attempt_index") != transport_index:
                raise DurablePairError(
                    f"provider attempt {index} transport-attempt index mismatch"
                )
            if transport_attempt.get("request_sha256") != request_sha256:
                raise DurablePairError(
                    f"provider attempt {index} transport request digest mismatch"
                )
            outcome = transport_attempt.get("outcome")
            if transport_index < len(transport_attempts) - 1:
                if outcome != "failure":
                    raise DurablePairError(
                        f"provider attempt {index} has non-final successful transport"
                    )
                if not isinstance(transport_attempt.get("error_type"), str):
                    raise DurablePairError(
                        f"provider attempt {index} failed transport lacks error evidence"
                    )
                if transport_attempt.get("provider_raw_response_sha256") is not None:
                    raise DurablePairError(
                        f"provider attempt {index} failed transport has a response digest"
                    )
            elif outcome != "success":
                raise DurablePairError(
                    f"provider attempt {index} final transport is not successful"
                )
        raw = attempt.get("provider_raw_response")
        if not isinstance(raw, Mapping):
            raise DurablePairError(f"provider attempt {index} lacks raw response")
        if attempt.get("provider_raw_response_sha256") != sha256_json(raw):
            raise DurablePairError(
                f"provider attempt {index} raw-response digest mismatch"
            )
        if transport_attempts[-1].get("provider_raw_response_sha256") != sha256_json(
            raw
        ):
            raise DurablePairError(
                f"provider attempt {index} final transport response digest mismatch"
            )
        for value_key, digest_key in (
            (
                "parsed_response_before_normalization",
                "parsed_response_before_normalization_sha256",
            ),
            ("canonical_response", "canonical_response_sha256"),
        ):
            value = attempt.get(value_key)
            digest = attempt.get(digest_key)
            if value is None:
                if digest is not None:
                    raise DurablePairError(
                        f"provider attempt {index} has digest without {value_key}"
                    )
            elif not isinstance(value, Mapping) or digest != sha256_json(value):
                raise DurablePairError(
                    f"provider attempt {index} digest mismatch: {value_key}"
                )

    final_attempt = attempts[-1]
    if final_attempt.get("provider_raw_response") != provider_response:
        raise DurablePairError(
            "top-level provider response is not the final provider attempt"
        )
    if final_attempt.get("parsed_response_before_normalization") != parsed_before:
        raise DurablePairError(
            "top-level pre-normalization response is not the final provider attempt"
        )
    if final_attempt.get("canonical_response") != response:
        raise DurablePairError(
            "top-level canonical response is not the final provider attempt"
        )
    if final_attempt.get("validation_errors") != []:
        raise DurablePairError("final provider attempt is not validation-clean")
    if metadata.get("seed") != final_attempt.get("request_seed"):
        raise DurablePairError(
            "metadata seed does not match the accepted provider request"
        )
    if metadata.get("accepted_request_sha256") != final_attempt.get("request_sha256"):
        raise DurablePairError(
            "metadata accepted request digest does not match the final provider attempt"
        )
    if metadata.get("max_output_tokens") != final_attempt.get(
        "requested_max_output_tokens"
    ):
        raise DurablePairError(
            "metadata output-token budget does not match the accepted provider request"
        )
    if "initial_seed" in metadata and metadata.get("initial_seed") != attempts[0].get(
        "request_seed"
    ):
        raise DurablePairError(
            "metadata initial seed does not match the first provider request"
        )

    provenance = metadata.get("response_provenance")
    expected_provenance = {
        "pair_schema_version": PAIR_SCHEMA_VERSION,
        "provider_attempt_count": len(attempts),
        "transport_attempt_count": sum(
            len(attempt["transport_attempts"]) for attempt in attempts
        ),
        "provider_attempts_sha256": pair["provider_attempts_sha256"],
        "provider_raw_response_sha256": pair["provider_raw_response_sha256"],
        "parsed_response_before_normalization_sha256": pair[
            "parsed_response_before_normalization_sha256"
        ],
        "canonical_response_sha256": pair["response_sha256"],
    }
    if provenance != expected_provenance:
        raise DurablePairError(
            "metadata response provenance does not match pair artifacts"
        )


__all__ = [
    "DurablePairError",
    "PAIR_SCHEMA_VERSION",
    "build_durable_pair",
    "validate_durable_pair",
]
