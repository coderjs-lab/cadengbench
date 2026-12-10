from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from pipeline.cadengbench_a_canonical_request import (
    build_canonical_request,
    canonical_evidence_signature,
)
from providers.anthropic_messages import (
    AnthropicMessagesAdapter,
    anthropic_structured_output_schema,
)
from providers.gemini_interactions import GeminiInteractionsAdapter
from providers.mock import MockAdapter
from providers.openai_compatible import (
    OpenAICompatibleAdapter,
    ProviderPayloadError,
)
from providers.openai_responses import (
    OpenAIResponsesAdapter,
    openai_structured_output_schema,
    response_output_text,
)
from tests.test_cadengbench_a_canonical_request import PROMPT_DIR, make_item


PROFILE = {
    "model_id": "fixture-model",
    "max_images_per_request": 20,
    "max_context_tokens": 128000,
    "max_output_tokens": 4096,
    "supports_vision": True,
    "supports_multiple_images": True,
    "supports_structured_output": True,
    "supports_temperature": True,
    "supports_reasoning_effort": False,
}


def test_adapters_preserve_the_same_canonical_evidence(tmp_path: Path) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    expected = canonical_evidence_signature(canonical)

    for adapter in (
        MockAdapter(),
        OpenAIResponsesAdapter(),
        OpenAICompatibleAdapter(),
        AnthropicMessagesAdapter(),
        GeminiInteractionsAdapter(),
    ):
        preflight = adapter.preflight(canonical, PROFILE)
        request = adapter.build_request(
            canonical, PROFILE, asset_root=item
        )
        assert preflight.passed is True
        assert preflight.evidence_signature == expected
        assert json.dumps(request)


def test_openai_mapping_uses_responses_structured_output(tmp_path: Path) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    request = OpenAIResponsesAdapter().build_request(
        canonical, PROFILE, asset_root=item
    )

    assert request["instructions"] == canonical["ordered_text"][0]["text"]
    assert request["input"][0]["content"][0]["type"] == "input_text"
    assert [
        content["type"] for content in request["input"][0]["content"][1:]
    ] == ["input_image", "input_image"]
    assert request["text"]["format"]["type"] == "json_schema"
    assert request["text"]["format"]["strict"] is True


def test_openai_schema_translation_adds_types_to_homogeneous_enums() -> None:
    translated = openai_structured_output_schema(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "fixture",
            "type": "object",
            "properties": {
                "label": {"enum": ["a", "b"]},
                "flag": {"enum": [True, False]},
                "score": {"enum": [1, 2.5]},
                "mixed": {"enum": ["a", 1]},
            },
        }
    )

    properties = translated["properties"]
    assert properties["label"]["type"] == "string"
    assert properties["flag"]["type"] == "boolean"
    assert properties["score"]["type"] == "number"
    assert "type" not in properties["mixed"]
    assert "$schema" not in translated
    assert "$id" not in translated


def test_a3_grounding_schema_uses_openai_strict_compatible_arrays_and_objects() -> None:
    schema_path = (
        Path(__file__).resolve().parents[1]
        / "prompts"
        / "cadengbench_a"
        / "a3_kinematic_grounding_v2"
        / "output_schema.json"
    )
    translated = openai_structured_output_schema(
        json.loads(schema_path.read_text(encoding="utf-8"))
    )
    serialized = json.dumps(translated)

    assert "prefixItems" not in serialized
    assert '"items": false' not in serialized
    vector3 = translated["$defs"]["vector3"]
    assert vector3["items"] == {"type": "number"}
    assert vector3["minItems"] == vector3["maxItems"] == 3
    for variant in translated["$defs"]["motionDirections"]["anyOf"]:
        assert variant["additionalProperties"] is False
        assert set(variant["properties"]) == set(variant["required"])


def test_openai_batch_payload_reconstructs_output_text() -> None:
    payload = {
        "id": "resp_fixture",
        "status": "completed",
        "output": [
            {
                "type": "reasoning",
                "content": [],
            },
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": '{"first":'},
                    {"type": "output_text", "text": '"second"}'},
                ],
            },
        ],
        "usage": {
            "input_tokens": 10,
            "output_tokens": 4,
            "total_tokens": 14,
            "output_tokens_details": {"reasoning_tokens": 1},
        },
    }

    assert response_output_text(payload) == '{"first":"second"}'
    result = OpenAIResponsesAdapter().extract_result(payload)
    assert result.raw_text == '{"first":"second"}'
    assert result.provider_response_id == "resp_fixture"
    assert result.usage == {
        "input_tokens": 10,
        "output_tokens": 4,
        "reasoning_tokens": 1,
        "total_tokens": 14,
    }


def test_openai_compatible_mapping_uses_chat_content(tmp_path: Path) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    request = OpenAICompatibleAdapter().build_request(
        canonical, PROFILE, asset_root=item
    )

    assert [message["role"] for message in request["messages"]] == [
        "system",
        "user",
    ]
    assert [
        content["type"] for content in request["messages"][1]["content"]
    ] == ["text", "image_url", "image_url"]
    assert request["response_format"]["type"] == "json_schema"


def test_openai_compatible_embeds_schema_when_provider_cannot_enforce_it(
    tmp_path: Path,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    profile = {
        **PROFILE,
        "supports_structured_output": False,
        "request_overrides": {"response_format": {"type": "json_object"}},
    }

    request = OpenAICompatibleAdapter().build_request(
        canonical, profile, asset_root=item
    )

    system_text = request["messages"][0]["content"]
    assert "OUTPUT OBJECT CONTRACT:" in system_text
    assert "Return one data instance" in system_text
    assert "Do not return or repeat the schema definition itself" in system_text
    assert "The top-level keys must be exactly:" in system_text
    assert '"ranked_hypotheses"' in system_text
    assert '"abstention"' in system_text
    assert '"$id"' not in system_text
    assert '"$schema"' not in system_text
    assert request["response_format"] == {"type": "json_object"}


def test_openai_compatible_extracts_nested_reasoning_usage() -> None:
    payload = {
        "id": "chatcmpl_fixture",
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "hidden reasoning",
                },
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 25,
            "completion_tokens_details": {"reasoning_tokens": 24},
            "total_tokens": 125,
        },
    }

    result = OpenAICompatibleAdapter().extract_result(payload)

    assert result.raw_text == ""
    assert result.usage == {
        "input_tokens": 100,
        "output_tokens": 25,
        "reasoning_tokens": 24,
        "total_tokens": 125,
    }


def test_openai_compatible_extracts_final_text_from_mistral_reasoning_chunks() -> None:
    payload = {
        "id": "mistral_fixture",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": [
                                {"type": "text", "text": "private analysis"}
                            ],
                        },
                        {"type": "text", "text": '{"assembly_id":"fixture"}'},
                    ],
                }
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 30,
            "total_tokens": 130,
        },
    }

    result = OpenAICompatibleAdapter().extract_result(payload)

    assert result.raw_text == '{"assembly_id":"fixture"}'
    assert "private analysis" not in result.raw_text


def test_openai_compatible_profile_overrides_are_exact(
    tmp_path: Path,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    profile = {
        **PROFILE,
        "include_image_detail": False,
        "max_tokens_field": "max_completion_tokens",
        "request_overrides": {
            "provider": {
                "only": ["DeepInfra"],
                "allow_fallbacks": False,
            }
        },
    }
    request = OpenAICompatibleAdapter().build_request(
        canonical, profile, asset_root=item
    )

    image = request["messages"][1]["content"][1]["image_url"]
    assert "detail" not in image
    assert request["max_completion_tokens"] == 2500
    assert "max_tokens" not in request
    assert request["provider"]["only"] == ["DeepInfra"]


def test_openai_compatible_packs_all_images_without_rescaling(
    tmp_path: Path,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    ordered_images = []
    specifications = (
        [("body_a", "clean_view", 4, (8, 8))]
        + [("body_a", "candidate_atlas", 5, (12, 8))]
        + [("body_b", "clean_view", 4, (8, 8))]
        + [("body_b", "candidate_atlas", 18, (12, 8))]
    )
    ordinal = 0
    for body_role, kind, count, size in specifications:
        for local_index in range(count):
            ordinal += 1
            relative_path = f"views/packed_fixture_{ordinal:02d}.png"
            path = item / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            color = (ordinal % 255, (ordinal * 3) % 255, (ordinal * 7) % 255)
            Image.new("RGB", size, color=color).save(path)
            payload = path.read_bytes()
            ordered_images.append(
                {
                    "body_role": body_role,
                    "bytes": len(payload),
                    "detail": "high",
                    "height": size[1],
                    "kind": kind,
                    "ordinal": ordinal,
                    "relative_path": relative_path,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "width": size[0],
                }
            )
    canonical = copy.deepcopy(canonical)
    canonical["ordered_images"] = ordered_images
    profile = {
        **PROFILE,
        "max_images_per_request": 8,
        "image_transport": {
            "mode": "packed_sheets_v1",
            "max_tiles_per_sheet": 6,
        },
    }
    adapter = OpenAICompatibleAdapter()

    preflight = adapter.preflight(canonical, profile)
    request = adapter.build_request(canonical, profile, asset_root=item)
    manifest = adapter.describe_image_transport(
        canonical, profile, asset_root=item
    )

    assert preflight.passed is True
    assert any(
        "maps 31 source images to 6 provider images" in warning
        for warning in preflight.warnings
    )
    content = request["messages"][1]["content"]
    image_blocks = [row for row in content if row["type"] == "image_url"]
    label_blocks = [row for row in content if row["type"] == "text"][1:]
    assert len(image_blocks) == 6
    assert len(label_blocks) == 6
    assert manifest is not None
    assert manifest["source_image_count"] == 31
    assert manifest["transport_image_count"] == 6
    assert sum(
        len(sheet["source_images"]) for sheet in manifest["sheets"]
    ) == 31
    assert manifest["source_tiles_rescaled"] is False

    first_url = image_blocks[0]["image_url"]["url"]
    packed_bytes = base64.b64decode(first_url.split(",", 1)[1])
    with Image.open(io.BytesIO(packed_bytes)) as packed:
        assert packed.size == (16, 16)
        assert packed.getpixel((0, 0)) == (1, 3, 7)
        assert packed.getpixel((8, 0)) == (2, 6, 14)


def test_openai_compatible_rejects_embedded_provider_error() -> None:
    with pytest.raises(ProviderPayloadError, match="maximum allowed of 8"):
        OpenAICompatibleAdapter().extract_result(
            {
                "error": {
                    "code": 400,
                    "message": (
                        "Total number of images exceeds the maximum allowed of 8."
                    ),
                }
            }
        )


def test_anthropic_mapping_uses_messages_structured_output(
    tmp_path: Path,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    request = AnthropicMessagesAdapter().build_request(
        canonical, PROFILE, asset_root=item
    )

    assert request["system"] == canonical["ordered_text"][0]["text"]
    assert [
        content["type"] for content in request["messages"][0]["content"]
    ] == ["text", "image", "image"]
    assert request["output_config"]["format"]["type"] == "json_schema"


def test_anthropic_schema_translation_preserves_local_constraints(
    tmp_path: Path,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    original = canonical["output_schema"]
    translated = anthropic_structured_output_schema(original)
    translated_text = json.dumps(translated, sort_keys=True)
    hypotheses = translated["properties"]["ranked_hypotheses"]
    hypothesis = hypotheses["items"]
    confidence = hypothesis["properties"]["confidence"]
    body_a = hypothesis["properties"]["body_a_candidate_id"]

    assert '"maxItems"' not in translated_text
    assert '"minimum"' not in translated_text
    assert '"maximum"' not in translated_text
    assert '"pattern"' not in translated_text
    assert hypotheses["description"] == "{maxItems: 3}"
    assert confidence["description"] == "{minimum: 0.0, maximum: 1.0}"
    assert "pattern:" in body_a["description"]
    assert hypothesis["additionalProperties"] is False
    assert (
        hypothesis["properties"]["joint_type"]["type"] == "string"
    )
    assert original["properties"]["ranked_hypotheses"]["maxItems"] == 3


def test_gemini_mapping_uses_interactions_structured_output(
    tmp_path: Path,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    request = GeminiInteractionsAdapter().build_request(
        canonical, PROFILE, asset_root=item
    )

    assert request["system_instruction"] == canonical["ordered_text"][0]["text"]
    assert [content["type"] for content in request["input"]] == [
        "text",
        "image",
        "image",
    ]
    assert request["response_format"]["mime_type"] == "application/json"
    assert request["store"] is False


def test_gemini_mapping_freezes_profile_thinking_level(
    tmp_path: Path,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    profile = {**PROFILE, "thinking_level": "minimal"}

    request = GeminiInteractionsAdapter().build_request(
        canonical, profile, asset_root=item
    )

    assert request["generation_config"]["max_output_tokens"] == 2500
    assert request["generation_config"]["thinking_level"] == "minimal"


def test_gemini_mapping_rejects_unknown_thinking_level(
    tmp_path: Path,
) -> None:
    item = make_item(tmp_path)
    canonical = build_canonical_request(
        item, PROMPT_DIR, partition="development"
    )
    profile = {**PROFILE, "thinking_level": "unbounded"}

    try:
        GeminiInteractionsAdapter().build_request(
            canonical, profile, asset_root=item
        )
    except ValueError as error:
        assert "unsupported Gemini thinking_level" in str(error)
    else:
        raise AssertionError("unknown thinking level should fail closed")


def test_gemini_usage_counts_thought_tokens_as_billable_output() -> None:
    response = {
        "id": "gemini-fixture",
        "status": "completed",
        "output_text": "{}",
        "usage": {
            "total_input_tokens": 100,
            "total_output_tokens": 20,
            "total_thought_tokens": 30,
            "total_tokens": 150,
        },
    }

    result = GeminiInteractionsAdapter().extract_result(response)

    assert result.usage == {
        "input_tokens": 100,
        "output_tokens": 20,
        "reasoning_tokens": 30,
        "billable_output_tokens": 50,
        "total_tokens": 150,
    }
