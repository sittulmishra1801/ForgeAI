"""Offline tests for OpenRouter's OpenAI-compatible client adapter."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.llm.client import (
    GeminiClient,
    LLMConfigurationError,
    LLMOutputTruncatedError,
    LLMStructuredOutputUnsupportedError,
    LLMStructuredValidationError,
    LLMUnavailableError,
    _strict_json_schema,
)
from app.evaluation.generator import _EvalBatchPayload
from app.models import GroundingReport, IntakeAnalysis, RequirementsDocument, UsageMetrics
from app.services.factory_service import FactoryService
from app.storage.db import ProjectStore


def _client(settings, monkeypatch: pytest.MonkeyPatch, responses: List[Dict[str, Any]]):
    requests: List[httpx.Request] = []
    results = iter(responses)
    original_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=next(results))

    monkeypatch.setattr(
        "app.llm.client.httpx.Client",
        lambda timeout: original_client(
            transport=httpx.MockTransport(handler),
            timeout=timeout,
        ),
    )
    return GeminiClient(settings), requests


def test_openrouter_structured_generation_uses_selected_model_and_usage(
    temp_settings, monkeypatch: pytest.MonkeyPatch
):
    temp_settings.llm_provider = "openrouter"
    temp_settings.openrouter_api_key = "openrouter-test-key"
    temp_settings.openrouter_model = "account/model-id"
    client, requests = _client(
        temp_settings,
        monkeypatch,
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"needs_clarification": false, '
                                '"clarity_summary": "Clear.", "questions": []}'
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23},
            }
        ],
    )
    usage = UsageMetrics()

    result = client.generate_structured(
        "Analyze this brief.",
        IntakeAnalysis,
        model="ignored-gemini-model",
        usage_tracker=usage,
    )

    request_payload = json.loads(requests[0].content)
    assert result.needs_clarification is False
    assert request_payload["model"] == "account/model-id"
    response_format = request_payload["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "IntakeAnalysis"
    assert response_format["json_schema"]["strict"] is True
    assert request_payload["provider"] == {"require_parameters": True}
    _assert_strict_schema(response_format["json_schema"]["schema"])
    assert requests[0].headers["Authorization"] == "Bearer openrouter-test-key"
    assert usage.total_llm_calls == 1
    assert usage.total_tokens == 23


def _assert_strict_schema(schema: Dict[str, Any]) -> None:
    assert "minItems" not in schema
    assert "maxItems" not in schema
    if schema.get("type") == "object":
        properties = schema.get("properties", {})
        assert schema.get("additionalProperties") is False
        assert schema.get("required") == list(properties)
    assert "$ref" not in schema
    for value in schema.values():
        if isinstance(value, dict):
            _assert_strict_schema(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _assert_strict_schema(item)


def test_strict_schemas_inline_refs_and_use_fixed_properties():
    eval_batch_schema = _strict_json_schema(_EvalBatchPayload)
    grounding_schema = _strict_json_schema(GroundingReport)
    intake_schema = _strict_json_schema(IntakeAnalysis)
    requirements_schema = _strict_json_schema(RequirementsDocument)

    _assert_strict_schema(eval_batch_schema)
    _assert_strict_schema(grounding_schema)
    _assert_strict_schema(intake_schema)
    _assert_strict_schema(requirements_schema)
    assert grounding_schema["required"] == list(grounding_schema["properties"])
    assert "minItems" not in eval_batch_schema["properties"]["cases"]
    assert "maxItems" not in eval_batch_schema["properties"]["cases"]
    assert intake_schema["properties"]["questions"]["items"]["properties"]["question_id"]
    clarification_properties = requirements_schema["properties"]["clarifications_applied"]["items"][
        "properties"
    ]
    assert set(clarification_properties) == {"question", "answer"}


def test_openrouter_strict_schema_rejection_is_actionable_without_retry(
    temp_settings, monkeypatch: pytest.MonkeyPatch
):
    temp_settings.llm_provider = "openrouter"
    temp_settings.openrouter_api_key = "openrouter-test-key"
    temp_settings.openrouter_model = "account/model-id"
    temp_settings.llm_max_retries = 4
    calls = 0
    original_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            400,
            json={"error": {"message": "no endpoint supports strict JSON Schema"}},
            request=request,
        )

    monkeypatch.setattr(
        "app.llm.client.httpx.Client",
        lambda timeout: original_client(
            transport=httpx.MockTransport(handler),
            timeout=timeout,
        ),
    )
    client = GeminiClient(temp_settings)

    with pytest.raises(LLMStructuredOutputUnsupportedError) as error:
        client.generate_structured("Analyze this.", GroundingReport)

    assert calls == 1
    assert error.value.status_code == 502
    assert error.value.failure_kind == "unsupported_structured_output"
    assert "structured_outputs support" in error.value.public_message
    assert "OPENROUTER_MODEL" in error.value.public_message
    assert "no endpoint supports" not in error.value.public_message
    assert "openrouter-test-key" not in error.value.public_message


def test_openrouter_malformed_strict_response_is_not_retried(
    temp_settings, monkeypatch: pytest.MonkeyPatch
):
    temp_settings.llm_provider = "openrouter"
    temp_settings.openrouter_api_key = "openrouter-test-key"
    temp_settings.openrouter_model = "account/model-id"
    temp_settings.llm_max_retries = 4
    client, requests = _client(
        temp_settings,
        monkeypatch,
        [{"choices": [{"message": {"content": '{"is_groundable": "not-a-boolean"}'}}]}],
    )

    with pytest.raises(LLMStructuredValidationError) as error:
        client.generate_structured("Analyze this.", GroundingReport)

    assert len(requests) == 1
    assert error.value.failure_kind == "pydantic_validation_failed"
    assert "local Pydantic validation" in error.value.public_message


def test_openrouter_truncation_has_distinct_actionable_error(
    temp_settings, monkeypatch: pytest.MonkeyPatch
):
    temp_settings.llm_provider = "openrouter"
    temp_settings.openrouter_api_key = "openrouter-test-key"
    temp_settings.openrouter_model = "account/model-id"
    temp_settings.llm_max_retries = 4
    client, requests = _client(
        temp_settings,
        monkeypatch,
        [
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": '{"cases": ['},
                    }
                ]
            }
        ],
    )

    with pytest.raises(LLMOutputTruncatedError) as error:
        client.generate_structured("Generate cases.", _EvalBatchPayload)

    assert len(requests) == 1
    assert error.value.failure_kind == "output_truncated"
    assert "truncated" in error.value.public_message.lower()
    assert "smaller evaluation batches" in error.value.public_message


def test_openrouter_executes_tool_calls_and_returns_final_answer(
    temp_settings, monkeypatch: pytest.MonkeyPatch
):
    temp_settings.llm_provider = "openrouter"
    temp_settings.openrouter_api_key = "openrouter-test-key"
    temp_settings.openrouter_model = "account/model-id"
    client, requests = _client(
        temp_settings,
        monkeypatch,
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "add_numbers",
                                        "arguments": '{"left": 2, "right": 3}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "The result is 5."}}]},
        ],
    )

    def add_numbers(left: int, right: int) -> int:
        """Add two numbers."""
        return left + right

    result = client.generate_text(
        "What is 2 + 3?",
        model="ignored-gemini-model",
        tools=[add_numbers],
    )

    second_payload = json.loads(requests[1].content)
    assert result == "The result is 5."
    assert len(requests) == 2
    assert second_payload["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "5",
    }


def test_openrouter_missing_key_or_model_fails_before_network(
    temp_settings, monkeypatch: pytest.MonkeyPatch
):
    temp_settings.llm_provider = "openrouter"
    temp_settings.openrouter_api_key = ""
    temp_settings.openrouter_model = ""
    client = GeminiClient(temp_settings)
    monkeypatch.setattr(
        "app.llm.client.httpx.Client",
        lambda **kwargs: pytest.fail("No network client should be constructed"),
    )

    with pytest.raises(LLMConfigurationError) as error:
        client.generate_text("Do not send this request.")

    assert "OPENROUTER_API_KEY" in error.value.public_message
    assert "OPENROUTER_MODEL" in error.value.public_message
    assert "openrouter-test-key" not in error.value.public_message


def test_openrouter_auth_error_is_not_retried_or_exposed(
    temp_settings, monkeypatch: pytest.MonkeyPatch
):
    temp_settings.llm_provider = "openrouter"
    temp_settings.openrouter_api_key = "openrouter-test-key"
    temp_settings.openrouter_model = "account/model-id"
    calls = 0
    original_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            401,
            json={"error": {"message": "openrouter-test-key is invalid"}},
            request=request,
        )

    monkeypatch.setattr(
        "app.llm.client.httpx.Client",
        lambda timeout: original_client(
            transport=httpx.MockTransport(handler),
            timeout=timeout,
        ),
    )
    client = GeminiClient(temp_settings)
    with pytest.raises(LLMUnavailableError) as error:
        client.generate_text("Hello")

    assert calls == 1
    assert error.value.status_code == 502
    assert "openrouter-test-key" not in error.value.public_message


def test_openrouter_exhausted_503_is_returned_as_sanitized_api_error(
    sample_hr_docs,
    temp_settings,
    hash_embedder,
    monkeypatch: pytest.MonkeyPatch,
):
    temp_settings.llm_provider = "openrouter"
    temp_settings.openrouter_api_key = "openrouter-test-key"
    temp_settings.openrouter_model = "account/model-id"
    temp_settings.llm_max_retries = 2
    calls = 0
    original_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            503,
            headers={"Retry-After": "0"},
            json={"error": {"message": "openrouter-test-key must not leak"}},
            request=request,
        )

    monkeypatch.setattr(
        "app.llm.client.httpx.Client",
        lambda timeout: original_client(
            transport=httpx.MockTransport(handler),
            timeout=timeout,
        ),
    )
    monkeypatch.setattr("app.llm.client.time.sleep", lambda _: None)
    service = FactoryService(
        settings=temp_settings,
        store=ProjectStore(temp_settings.db_path),
        llm=GeminiClient(temp_settings),
        embedder=hash_embedder,
    )
    project = service.create_project(
        "OpenRouter transient error",
        "Answer employee HR questions using the uploaded policies.",
    )
    for path in sample_hr_docs.iterdir():
        service.upload_file(project.project_id, path.name, path.read_bytes())

    with TestClient(create_app(service)) as client:
        response = client.post(f"/api/projects/{project.project_id}/intake")

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "unavailable"
    assert "temporarily unavailable" in response.json()["detail"]["message"].lower()
    assert "OPENROUTER_MODEL" in response.json()["detail"]["message"]
    assert "openrouter-test-key" not in response.text
    assert calls == 2
