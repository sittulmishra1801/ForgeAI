"""Tests for transient Gemini failures and safe API error translation."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, List

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai.errors import ClientError, ServerError

from app.main import create_app
from app.llm.client import GeminiClient, LLMConfigurationError, LLMTimeoutError, LLMUnavailableError
from app.models import IntakeAnalysis
from app.services.factory_service import FactoryService
from app.storage.db import ProjectStore


class FakeModels:
    def __init__(self, outcomes: List[Any]):
        self.outcomes = outcomes
        self.calls = 0

    def generate_content(self, **kwargs: Any) -> Any:
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeGeminiClient:
    def __init__(self, outcomes: List[Any]):
        self.models = FakeModels(outcomes)


def _provider_error(error_type: type[Exception], status_code: int, status: str) -> Exception:
    return error_type(
        status_code,
        {"error": {"message": "provider-secret-value", "status": status}},
    )


def test_structured_call_retries_transient_failures_then_succeeds(
    temp_settings, monkeypatch: pytest.MonkeyPatch
):
    temp_settings.llm_max_retries = 3
    response = SimpleNamespace(
        text='{"needs_clarification": false, "clarity_summary": "Clear brief.", "questions": []}',
        usage_metadata=None,
    )
    retry_after_response = httpx.Response(503, headers={"Retry-After": "4"})
    outcomes = [
        _provider_error(ServerError, 504, "DEADLINE_EXCEEDED"),
        ServerError(
            503,
            {"error": {"message": "provider-secret-value", "status": "UNAVAILABLE"}},
            response=retry_after_response,
        ),
        response,
    ]
    fake_client = FakeGeminiClient(outcomes)
    client = GeminiClient(temp_settings)
    client._client = fake_client
    delays: List[float] = []
    monkeypatch.setattr("app.llm.client.time.sleep", delays.append)
    monkeypatch.setattr("app.llm.client.random.uniform", lambda lower, upper: 0.25)

    result = client.generate_structured("brief", IntakeAnalysis)

    assert result.needs_clarification is False
    assert fake_client.models.calls == 3
    assert delays[0] == 0.25
    assert delays[1] == 4.0


@pytest.mark.parametrize(
    ("status_code", "provider_status", "error_type", "expected_status", "expected_calls"),
    [
        (503, "UNAVAILABLE", ServerError, 503, 2),
        (504, "DEADLINE_EXCEEDED", ServerError, 504, 2),
        (401, "UNAUTHENTICATED", ClientError, 502, 1),
    ],
)
def test_intake_translates_provider_errors_without_secrets_or_losing_project(
    sample_hr_docs,
    temp_settings,
    hash_embedder,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    status_code: int,
    provider_status: str,
    error_type: type[Exception],
    expected_status: int,
    expected_calls: int,
):
    temp_settings.llm_max_retries = 2
    temp_settings.gemini_api_key = "test-api-key-secret"
    error = _provider_error(error_type, status_code, provider_status)
    fake_client = FakeGeminiClient([error])
    llm = GeminiClient(temp_settings)
    llm._client = fake_client
    monkeypatch.setattr("app.llm.client.time.sleep", lambda _: None)

    service = FactoryService(
        settings=temp_settings,
        store=ProjectStore(temp_settings.db_path),
        llm=llm,
        embedder=hash_embedder,
    )
    project = service.create_project(
        "Transient Intake",
        "Answer employee HR questions using the uploaded policies.",
    )
    for path in sample_hr_docs.iterdir():
        service.upload_file(project.project_id, path.name, path.read_bytes())

    caplog.set_level(logging.WARNING, logger="forgeai")
    with TestClient(create_app(service)) as client:
        response = client.post(f"/api/projects/{project.project_id}/intake")
        persisted = client.get(f"/api/projects/{project.project_id}")

    assert response.status_code == expected_status
    detail = response.json()["detail"]
    assert "provider-secret-value" not in str(detail)
    assert "test-api-key-secret" not in str(detail)
    assert detail["code"] == (
        "timeout" if status_code == 504 else "configuration" if status_code == 401 else "unavailable"
    )
    assert fake_client.models.calls == expected_calls
    assert persisted.status_code == 200
    assert persisted.json()["brief"] == project.brief
    assert len(persisted.json()["documents"]) == len(list(sample_hr_docs.iterdir()))
    assert "provider-secret-value" not in caplog.text
    assert "test-api-key-secret" not in caplog.text
    if status_code == 503:
        assert "try again" in detail["message"].lower()
        assert "GEMINI_FACTORY_MODEL" in detail["message"]
    if status_code == 504:
        assert "timeout" in detail["message"].lower()
    if status_code == 401:
        assert "GEMINI_API_KEY" in detail["message"]


def test_failure_types_preserve_timeout_and_configuration():
    timeout = LLMTimeoutError(provider_status_code=504)
    unavailable = LLMUnavailableError(provider_status_code=503)
    configuration = LLMConfigurationError(provider_status_code=401)

    assert timeout.status_code == 504
    assert timeout.failure_kind == "timeout"
    assert unavailable.status_code == 503
    assert unavailable.failure_kind == "unavailable"
    assert configuration.status_code == 502
    assert configuration.failure_kind == "configuration"
