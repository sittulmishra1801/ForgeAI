"""FastAPI route definitions for ForgeAI."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.document_processing.loader import DocumentValidationError
from app.llm.client import BudgetExceededError, LLMUnavailableError
from app.logging_config import logger
from app.models import (
    AgentProjectRecord,
    BaselineComparison,
    ChatRequest,
    ChatResponse,
    ClarifyingAnswer,
    RegressionTestReport,
    RequirementsDocument,
)
from app.reporting.reporter import render_report_markdown
from app.services.factory_service import FactoryService

router = APIRouter(prefix="/api", tags=["ForgeAI"])


def _llm_http_exception(exc: LLMUnavailableError) -> HTTPException:
    logger.warning(
        "LLM provider request failed: kind=%s provider_status=%s",
        exc.failure_kind,
        exc.provider_status_code if exc.provider_status_code is not None else "n/a",
    )
    return HTTPException(
        status_code=exc.status_code,
        detail={"code": exc.failure_kind, "message": exc.public_message},
    )


def get_factory_service(request: Request) -> FactoryService:
    svc = getattr(request.app.state, "factory_service", None)
    if svc is None:
        svc = FactoryService()
        request.app.state.factory_service = svc
    return svc


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    brief: str = Field(min_length=15, max_length=4000)


class ClarificationsSubmitRequest(BaseModel):
    answers: List[ClarifyingAnswer] = Field(default_factory=list)


class BuildPipelineRequest(BaseModel):
    enable_prompt_tournament: bool = False


class BaselineCompareRequest(BaseModel):
    baseline_name: str = Field(default="Manual Human Baseline", min_length=2, max_length=120)
    baseline_system_prompt: str = Field(min_length=10, max_length=6000)


@router.get("/health")
def health_check(svc: FactoryService = Depends(get_factory_service)):
    return {
        "status": "ok",
        "app": svc.settings.app_name,
        "llm_provider": svc.settings.llm_provider,
        "llm_api_configured": svc.settings.llm_api_configured,
        "gemini_api_configured": (
            svc.settings.llm_provider == "gemini" and svc.settings.llm_api_configured
        ),
        "factory_model": svc.settings.factory_model,
        "agent_model": svc.settings.agent_model,
        "judge_model": svc.settings.judge_model,
        "embedding_model": svc.settings.embedding_model,
        "max_optimization_iterations": svc.settings.max_optimization_iterations,
    }


@router.get("/stats")
def aggregate_stats(svc: FactoryService = Depends(get_factory_service)):
    return svc.store.get_aggregate_stats()


@router.get("/projects", response_model=List[AgentProjectRecord])
def list_projects(svc: FactoryService = Depends(get_factory_service)):
    return svc.store.list_all()


@router.post("/projects", response_model=AgentProjectRecord)
def create_project(
    payload: CreateProjectRequest,
    svc: FactoryService = Depends(get_factory_service),
):
    return svc.create_project(name=payload.name, brief=payload.brief)


@router.get("/projects/{project_id}", response_model=AgentProjectRecord)
def get_project(project_id: str, svc: FactoryService = Depends(get_factory_service)):
    project = svc.store.get(project_id)
    if not project:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    return project


@router.get("/projects/{project_id}/versions", response_model=List[AgentProjectRecord])
def get_project_versions(project_id: str, svc: FactoryService = Depends(get_factory_service)):
    if not svc.store.get(project_id):
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    return svc.store.list_versions(project_id)


@router.delete("/projects/{project_id}")
def delete_project(project_id: str, svc: FactoryService = Depends(get_factory_service)):
    deleted = svc.store.delete(project_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    return {"deleted": True, "project_id": project_id}


@router.post("/projects/{project_id}/documents", response_model=AgentProjectRecord)
async def upload_documents(
    project_id: str,
    files: List[UploadFile] = File(...),
    svc: FactoryService = Depends(get_factory_service),
):
    project: Optional[AgentProjectRecord] = None
    try:
        for file in files:
            # Stop at the configured limit + 1 instead of buffering an unbounded
            # multipart upload before the service can validate its size.
            content = await file.read(svc.settings.max_upload_bytes + 1)
            project = svc.upload_file(project_id, file.filename or "upload.txt", content)
        assert project is not None
        return project
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DocumentValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/projects/{project_id}/documents/{filename}", response_model=AgentProjectRecord)
def remove_document(
    project_id: str,
    filename: str,
    svc: FactoryService = Depends(get_factory_service),
):
    try:
        return svc.remove_file(project_id, filename)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/projects/{project_id}/intake", response_model=AgentProjectRecord)
def run_intake(project_id: str, svc: FactoryService = Depends(get_factory_service)):
    try:
        return svc.run_intake_analysis(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise _llm_http_exception(exc) from None


@router.post("/projects/{project_id}/clarifications", response_model=AgentProjectRecord)
def submit_clarifications(
    project_id: str,
    payload: ClarificationsSubmitRequest,
    svc: FactoryService = Depends(get_factory_service),
):
    try:
        return svc.submit_clarifications_and_build_requirements(project_id, payload.answers)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise _llm_http_exception(exc) from None


@router.put("/projects/{project_id}/requirements", response_model=AgentProjectRecord)
def approve_requirements(
    project_id: str,
    payload: RequirementsDocument,
    svc: FactoryService = Depends(get_factory_service),
):
    try:
        return svc.approve_or_update_requirements(project_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise _llm_http_exception(exc) from None


@router.post("/projects/{project_id}/build", response_model=AgentProjectRecord)
def build_agent_and_optimize(
    project_id: str,
    payload: BuildPipelineRequest = BuildPipelineRequest(),
    svc: FactoryService = Depends(get_factory_service),
):
    try:
        return svc.run_build_eval_optimize(
            project_id, enable_prompt_tournament=payload.enable_prompt_tournament
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, BudgetExceededError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise _llm_http_exception(exc) from None


@router.post("/projects/{project_id}/baseline-compare", response_model=BaselineComparison)
def compare_baseline(
    project_id: str,
    payload: BaselineCompareRequest,
    svc: FactoryService = Depends(get_factory_service),
):
    try:
        return svc.run_baseline_comparison(
            project_id,
            baseline_name=payload.baseline_name,
            baseline_system_prompt=payload.baseline_system_prompt,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise _llm_http_exception(exc) from None


@router.post("/projects/{project_id}/regression-test", response_model=RegressionTestReport)
def regression_test(project_id: str, svc: FactoryService = Depends(get_factory_service)):
    try:
        return svc.run_regression_test(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise _llm_http_exception(exc) from None


@router.post("/projects/{project_id}/chat", response_model=ChatResponse)
def chat_with_agent(
    project_id: str,
    payload: ChatRequest,
    svc: FactoryService = Depends(get_factory_service),
):
    try:
        return svc.chat(project_id, payload.message)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise _llm_http_exception(exc) from None


@router.delete("/projects/{project_id}/chat", response_model=AgentProjectRecord)
def clear_chat_history(project_id: str, svc: FactoryService = Depends(get_factory_service)):
    try:
        return svc.clear_chat(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/projects/{project_id}/export/markdown", response_class=PlainTextResponse)
def export_report_md(project_id: str, svc: FactoryService = Depends(get_factory_service)):
    project = svc.store.get(project_id)
    if not project or not project.final_report:
        raise HTTPException(status_code=404, detail="Final report not available for this project.")
    return render_report_markdown(project.final_report)
