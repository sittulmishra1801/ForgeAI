"""FastAPI endpoint integration tests using TestClient and mocked Gemini."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.factory_service import FactoryService
from app.storage.db import ProjectStore
from tests.conftest import MockLLMClient


def test_api_full_lifecycle(sample_hr_docs: Path, temp_settings, hash_embedder):
    store = ProjectStore(temp_settings.db_path)
    svc = FactoryService(
        settings=temp_settings,
        store=store,
        llm=MockLLMClient(simulate_initial_defect=True),
        embedder=hash_embedder,
    )
    fastapi_app = create_app(factory_service=svc)

    with TestClient(fastapi_app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["app"] == "ForgeAI"

        created = client.post(
            "/api/projects",
            json={
                "name": "API HR Agent",
                "brief": "Answer HR leave and benefits questions strictly from uploaded policies.",
            },
        )
        assert created.status_code == 200
        pid = created.json()["project_id"]

        files_payload = [
            ("files", (p.name, p.read_bytes(), "application/octet-stream"))
            for p in sample_hr_docs.iterdir()
        ]
        uploaded = client.post(f"/api/projects/{pid}/documents", files=files_payload)
        assert uploaded.status_code == 200
        assert len(uploaded.json()["documents"]) == 2

        intake = client.post(f"/api/projects/{pid}/intake")
        assert intake.status_code == 200
        assert intake.json()["requirements"] is not None

        built = client.post(f"/api/projects/{pid}/build", json={"enable_prompt_tournament": False})
        assert built.status_code == 200
        data = built.json()
        assert data["stage"] == "completed"
        assert data["final_report"] is not None

        chat = client.post(
            f"/api/projects/{pid}/chat",
            json={"message": "What is the maternity leave duration?"},
        )
        assert chat.status_code == 200
        assert "16 weeks" in chat.json()["answer"]

        md = client.get(f"/api/projects/{pid}/export/markdown")
        assert md.status_code == 200
        assert "ForgeAI Final Evaluation Report" in md.text

        stats = client.get("/api/stats")
        assert stats.status_code == 200
        assert stats.json()["completed_agents"] == 1

