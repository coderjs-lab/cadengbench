from __future__ import annotations

import base64
import copy
import mimetypes
from pathlib import Path
from typing import Any

from .base import (
    ProviderAdapter,
    ProviderCapabilities,
    ProviderResult,
    capacity_from_profile,
)


def gemini_structured_output_schema(schema: dict[str, Any]) -> dict[str, Any]:
    translated = copy.deepcopy(schema)

    def visit(value: Any) -> Any:
        if isinstance(value, dict):
            variants = value.get("oneOf")
            if (
                isinstance(variants, list)
                and len(variants) == 2
                and any(item.get("type") == "null" for item in variants)
            ):
                non_null = next(
                    item for item in variants if item.get("type") != "null"
                )
                value.pop("oneOf")
                value.update(copy.deepcopy(non_null))
                base_type = value.get("type")
                value["type"] = [base_type, "null"]
            for child in list(value.values()):
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        return value

    visit(translated)
    translated.pop("$schema", None)
    translated.pop("$id", None)
    return translated


class GeminiInteractionsAdapter(ProviderAdapter):
    adapter_id = "gemini_interactions_v1"

    def __init__(self, client: Any | None = None) -> None:
        self.client = client

    def capabilities(self, model_profile: dict[str, Any]) -> ProviderCapabilities:
        return capacity_from_profile(
            model_profile, structured_output_default=True
        )

    def build_request(
        self,
        canonical_request: dict[str, Any],
        model_profile: dict[str, Any],
        *,
        asset_root: Path,
    ) -> dict[str, Any]:
        input_blocks: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": canonical_request["ordered_text"][1]["text"],
            }
        ]
        for image in canonical_request["ordered_images"]:
            path = asset_root / image["relative_path"]
            input_blocks.append(
                {
                    "type": "image",
                    "data": base64.b64encode(path.read_bytes()).decode("ascii"),
                    "mime_type": (
                        mimetypes.guess_type(path.name)[0]
                        or "application/octet-stream"
                    ),
                }
            )
        request: dict[str, Any] = {
            "model": model_profile["model_id"],
            "system_instruction": canonical_request["ordered_text"][0]["text"],
            "input": input_blocks,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": gemini_structured_output_schema(
                    canonical_request["output_schema"]
                ),
            },
            "generation_config": {
                "max_output_tokens": canonical_request["inference_policy"][
                    "max_output_tokens"
                ]
            },
            "store": False,
        }
        capabilities = self.capabilities(model_profile)
        if capabilities.temperature:
            request["generation_config"][
                "temperature"
            ] = canonical_request["inference_policy"]["temperature"]
        thinking_level = model_profile.get("thinking_level")
        if thinking_level is not None:
            if thinking_level not in {"minimal", "low", "medium", "high"}:
                raise ValueError(
                    f"unsupported Gemini thinking_level: {thinking_level}"
                )
            request["generation_config"]["thinking_level"] = thinking_level
        return request

    def invoke(
        self, provider_request: dict[str, Any], model_profile: dict[str, Any]
    ) -> Any:
        del model_profile
        if self.client is None:
            raise RuntimeError("Gemini client is not configured")
        return self.client.interactions.create(**provider_request)

    def extract_result(self, provider_response: Any) -> ProviderResult:
        if isinstance(provider_response, dict):
            payload = copy.deepcopy(provider_response)
            raw_text = str(payload.get("output_text") or "")
        else:
            if hasattr(provider_response, "model_dump"):
                payload = provider_response.model_dump(mode="json")
            elif hasattr(provider_response, "to_json_dict"):
                payload = provider_response.to_json_dict()
            else:
                payload = {"repr": repr(provider_response)}
            raw_text = str(
                getattr(provider_response, "output_text", "")
                or payload.get("output_text")
                or ""
            )
        usage = payload.get("usage") or payload.get("usage_metadata") or {}
        input_tokens = int(
            usage.get("total_input_tokens")
            or usage.get("prompt_token_count")
            or 0
        )
        output_tokens = int(
            usage.get("total_output_tokens")
            or usage.get("candidates_token_count")
            or 0
        )
        reasoning_tokens = int(
            usage.get("total_thought_tokens")
            or usage.get("thoughts_token_count")
            or usage.get("reasoning_tokens")
            or 0
        )
        return ProviderResult(
            raw_text=raw_text,
            response_payload=payload,
            usage={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": reasoning_tokens,
                "billable_output_tokens": output_tokens + reasoning_tokens,
                "total_tokens": int(
                    usage.get("total_token_count")
                    or usage.get("total_tokens")
                    or input_tokens + output_tokens
                ),
            },
            provider_response_id=payload.get("id"),
            status=payload.get("status"),
        )

    def classify_transport_error(self, error: BaseException) -> bool:
        if super().classify_transport_error(error):
            return True
        return error.__class__.__name__ in {
            "ClientError",
            "DeadlineExceeded",
            "InternalServerError",
            "ResourceExhausted",
            "ServerError",
            "ServiceUnavailable",
            "TooManyRequests",
        }
