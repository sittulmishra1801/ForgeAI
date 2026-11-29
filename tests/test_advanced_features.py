"""Tests for advanced features: iteration cap, budget limits, checkpoint, baseline comparison, and regression."""

from __future__ import annotations

from pathlib import Path

from app.models import ProjectStage, UsageMetrics
from app.services.factory_service import FactoryService
from app.storage.db import ProjectStore
from tests.conftest import MockLLMClient


def test_optimizer_enforces_max_three_iterations(sample_hr_docs: Path, temp_settings, hash_embedder):
    # Even if we try setting higher, CriticOptimizer hard-caps at 3
    temp_settings.max_optimization_iterations = 5
    store = ProjectStore(temp_settings.db_path)
    svc = FactoryService(
        settings=temp_settings,
        store=store,
        llm=MockLLMClient(simulate_initial_defect=True),
        embedder=hash_embedder,
    )
    proj = svc.create_project("Iter Cap Test", "Answer HR policy questions from uploaded PDFs.")
    for f in sample_hr_docs.iterdir():
        svc.upload_file(proj.project_id, f.name, f.read_bytes())
    svc.run_intake_analysis(proj.project_id)
    finished = svc.run_build_eval_optimize(proj.project_id)
    assert len(finished.iteration_logs) <= 3


def test_human_checkpoint_baseline_and_regression(sample_hr_docs: Path, temp_settings, hash_embedder):
    store = ProjectStore(temp_settings.db_path)
    svc = FactoryService(
        settings=temp_settings,
        store=store,
        llm=MockLLMClient(simulate_initial_defect=True),
        embedder=hash_embedder,
    )
    proj = svc.create_project("Checkpoint & Regression", "Answer HR policy questions strictly from docs.")
    for f in sample_hr_docs.iterdir():
        svc.upload_file(proj.project_id, f.name, f.read_bytes())
    proj = svc.run_intake_analysis(proj.project_id)
    assert proj.requirements is not None

    # Human checkpoint edits requirements
    edited = proj.requirements.model_copy(deep=True)
    edited.tone_and_style = "Warm, concise, and strictly evidence-based"
    proj = svc.approve_or_update_requirements(proj.project_id, edited)
    assert proj.stage == ProjectStage.GROUNDING_CHECKED
    assert proj.requirements.approved_by_human is True

    finished = svc.run_build_eval_optimize(proj.project_id)
    assert finished.stage == ProjectStage.COMPLETED

    # Baseline comparison
    comp = svc.run_baseline_comparison(
        finished.project_id,
        baseline_name="Manual Prompt",
        baseline_system_prompt="Answer briefly from HR docs.",
    )
    assert comp.baseline_name == "Manual Prompt"
    assert comp.factory_overall_score >= 0.0

    # Modify a source document and run regression test
    svc.upload_file(
        finished.project_id,
        "hr_benefits.txt",
        b"OceanAI Employee Benefits\nRemote work stipend updated to $750 annually.\nPaternity leave is 4 weeks paid.",
    )
    reg = svc.run_regression_test(finished.project_id)
    assert "hr_benefits.txt" in reg.changed_files
    assert reg.new_scorecard.total_cases >= 20


def test_budget_enforcement_stops_when_exceeded(temp_settings):
    from app.llm.client import BudgetExceededError, GeminiClient

    temp_settings.gemini_api_key = "fake-key"
    temp_settings.max_total_tokens_per_run = 100
    client = GeminiClient(temp_settings)
    tracker = UsageMetrics(total_tokens=150)
    try:
        client._check_budget(tracker)
        assert False, "Expected BudgetExceededError"
    except BudgetExceededError:
        assert tracker.budget_exceeded is True
        assert tracker.budget_stop_reason is not None

