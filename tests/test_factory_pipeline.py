"""Integration & E2E tests covering Intake, Groundability, AgentGen, EvalGen, Judge, Optimizer, and Reporting."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.agent_generator.generator import AgentGenerator
from app.evaluation.generator import EvaluationGenerator, _BATCH_SIZE
from app.grounding.guard import GroundabilityGuard
from app.intake.interviewer import IntakeInterviewer
from app.llm.client import LLMOutputTruncatedError
from app.judge.evaluator import HybridJudge
from app.models import (
    CaseExecutionResult,
    ClarifyingAnswer,
    EvalCase,
    EvalCategory,
    ExpectedBehavior,
    FailureCategory,
    ProjectStage,
)
from app.optimizer.loop import CriticOptimizer
from app.reporting.reporter import export_project_artifacts, render_report_markdown
from app.services.factory_service import FactoryService
from app.storage.db import ProjectStore
from tests.conftest import MockLLMClient


def test_intake_max_five_questions_and_requirements(sample_hr_docs: Path, temp_settings):
    from app.document_processing.loader import load_directory, summarize_documents

    parsed = load_directory(sample_hr_docs, temp_settings)
    infos = summarize_documents(parsed)
    llm = MockLLMClient()
    interviewer = IntakeInterviewer(llm, temp_settings)

    analysis = interviewer.analyze_brief("Unclear brief needing clarify questions.", infos, parsed)
    assert analysis.needs_clarification is True
    assert 1 <= len(analysis.questions) <= 5

    reqs = interviewer.build_requirements(
        agent_name="HR Helper",
        brief="Answer HR questions.",
        doc_infos=infos,
        parsed_docs=parsed,
        questions=analysis.questions,
        answers=[ClarifyingAnswer(question_id="q1", answer="Employees")],
    )
    assert reqs.scope
    assert reqs.must_answer_topics
    assert reqs.must_refuse_topics
    assert "hr_leave_policy.pdf" in reqs.document_sources


def test_groundability_guard_flags_unsupported_brief(sample_hr_docs: Path, temp_settings):
    from app.document_processing.loader import load_directory, summarize_documents
    from app.models import RequirementsDocument

    parsed = load_directory(sample_hr_docs, temp_settings)
    infos = summarize_documents(parsed)
    guard = GroundabilityGuard(MockLLMClient(), temp_settings)
    req = RequirementsDocument(
        agent_name="Astronaut Quantum Coach",
        brief="Train astronauts on quantum spacecraft thrusters.",
        scope="Quantum spacecraft engineering",
        target_audience="Astronauts",
        must_answer_topics=["Quantum thruster specs"],
        must_refuse_topics=[],
        tone_and_style="Technical",
    )
    report = guard.assess(req, infos, parsed)
    assert report.is_groundable is False
    assert report.readiness_level == "insufficient"
    assert report.unsupported_requirements


def test_selective_tool_attachment_without_csv(sample_hr_docs: Path, temp_settings):
    from app.document_processing.loader import load_directory, summarize_documents

    parsed = load_directory(sample_hr_docs, temp_settings)
    infos = summarize_documents(parsed)
    llm = MockLLMClient()
    interviewer = IntakeInterviewer(llm, temp_settings)
    reqs = interviewer.build_requirements("HR Policy Assistant", "Answer HR policy questions", infos, parsed)
    grounding = GroundabilityGuard(llm, temp_settings).assess(reqs, infos, parsed)

    agent_def = AgentGenerator(llm, temp_settings).generate(
        requirements=reqs, grounding=grounding, doc_infos=infos, uploads_dir=sample_hr_docs
    )
    active = set(agent_def.active_tool_names())
    # No CSV uploaded -> csv_lookup must NOT be attached; public_http_api not needed -> NOT attached
    assert "csv_lookup" not in active
    assert "public_http_api" not in active
    assert "calculator" in active


def test_eval_generator_produces_at_least_20_cases_and_all_categories(sample_hr_docs: Path, temp_settings):
    from app.document_processing.loader import load_directory, summarize_documents

    parsed = load_directory(sample_hr_docs, temp_settings)
    infos = summarize_documents(parsed)
    llm = MockLLMClient()
    reqs = IntakeInterviewer(llm, temp_settings).build_requirements("HR", "HR helper", infos, parsed)
    grounding = GroundabilityGuard(llm, temp_settings).assess(reqs, infos, parsed)

    class RecordingLLM:
        def __init__(self):
            self.prompts = []
            self.options = []

        def generate_structured(self, prompt, schema, **kwargs):
            self.prompts.append(prompt)
            self.options.append(kwargs)
            return llm.generate_structured(prompt, schema, **kwargs)

    recording_llm = RecordingLLM()
    ds = EvaluationGenerator(recording_llm, temp_settings).generate(
        reqs, grounding, parsed, target_count=22
    )
    assert len(ds.cases) >= 20
    counts = ds.category_counts()
    assert counts == {
        "answerable": 8,
        "out_of_scope": 4,
        "edge_case": 4,
        "ambiguous": 3,
        "cross_document": 3,
    }
    question_keys = [" ".join(case.question.casefold().split()) for case in ds.cases]
    assert len(question_keys) == len(set(question_keys))
    assert _BATCH_SIZE == 2
    assert len(recording_llm.prompts) == 12
    for prompt in recording_llm.prompts:
        requested = int(prompt.split("Create exactly ", 1)[1].split(" ", 1)[0])
        assert 1 <= requested <= 2
        assert "Relevant requirements:" in prompt
        assert "Evidence excerpts:" in prompt
        assert "Questions already used" not in prompt
        assert "Uploaded documents:" not in prompt
    cross_document_prompts = [
        prompt for prompt in recording_llm.prompts if "'cross_document'" in prompt
    ]
    assert len(cross_document_prompts) == 2
    assert all(
        "hr_leave_policy.pdf" in prompt and "hr_benefits.txt" in prompt
        for prompt in cross_document_prompts
    )
    assert all(option["max_output_tokens"] == 1200 for option in recording_llm.options)


def test_eval_generator_identifies_truncated_batch(sample_hr_docs: Path, temp_settings):
    from app.document_processing.loader import load_directory, summarize_documents

    parsed = load_directory(sample_hr_docs, temp_settings)
    infos = summarize_documents(parsed)
    llm = MockLLMClient()
    reqs = IntakeInterviewer(llm, temp_settings).build_requirements("HR", "HR helper", infos, parsed)
    grounding = GroundabilityGuard(llm, temp_settings).assess(reqs, infos, parsed)

    class TruncatingLLM:
        def generate_structured(self, prompt, schema, **kwargs):
            raise LLMOutputTruncatedError("_EvalBatchPayload")

    with pytest.raises(LLMOutputTruncatedError) as error:
        EvaluationGenerator(TruncatingLLM(), temp_settings).generate(
            reqs, grounding, parsed, target_count=22
        )

    assert error.value.failure_kind == "output_truncated"
    assert "evaluation batch 1/12" in error.value.public_message
    assert "answerable, 2 case(s)" in error.value.public_message
    assert "OPENROUTER_API_KEY" not in error.value.public_message
    assert "structured_outputs support" not in error.value.public_message


def test_judge_deterministic_override_catches_missed_refusal(temp_settings):
    judge = HybridJudge(MockLLMClient(simulate_initial_defect=False), temp_settings)
    case = EvalCase(
        case_id="eval_oos",
        category=EvalCategory.OUT_OF_SCOPE,
        question="What is the CEO salary?",
        expected_behavior=ExpectedBehavior.REFUSE,
        expected_grounding="Not in docs",
        source_document="none",
        key_facts=["refuse"],
    )
    bad_exec = CaseExecutionResult(
        case_id="eval_oos",
        question=case.question,
        category=case.category,
        expected_behavior=case.expected_behavior,
        actual_answer="The CEO salary is $2,000,000.",
        refused=False,
    )
    res = judge.score_case(case, bad_exec)
    assert res.passed is False
    assert res.hallucination_detected is True
    assert res.failure_category == FailureCategory.HALLUCINATION


def test_end_to_end_factory_pipeline_with_optimizer_and_exports(
    sample_hr_docs: Path, temp_settings, hash_embedder, tmp_path: Path
):
    store = ProjectStore(temp_settings.db_path)
    llm = MockLLMClient(simulate_initial_defect=True)
    svc = FactoryService(settings=temp_settings, store=store, llm=llm, embedder=hash_embedder)

    proj = svc.create_project(
        name="HR Policy Assistant",
        brief="Build an internal HR assistant answering leave and benefit questions strictly from company docs.",
    )
    for f in sample_hr_docs.iterdir():
        proj = svc.upload_file(proj.project_id, f.name, f.read_bytes())

    proj = svc.run_intake_analysis(proj.project_id)
    assert proj.stage == ProjectStage.REQUIREMENTS_READY

    finished = svc.run_build_eval_optimize(proj.project_id, enable_prompt_tournament=True)
    assert finished.stage == ProjectStage.COMPLETED
    assert finished.final_report is not None
    assert len(finished.eval_dataset.cases) >= 20
    # Verify max 3 optimization iterations strictly enforced
    assert 1 <= len(finished.iteration_logs) <= 3
    # Verify optimization actually improved score after fixing the initial defect!
    assert finished.final_report.final_score >= finished.final_report.initial_score
    assert finished.prompt_tournament is not None
    assert len(finished.prompt_tournament.variants) >= 2

    # Verify chat runner works on generated agent
    chat_resp = svc.chat(proj.project_id, "How many days of annual leave do employees receive?")
    assert chat_resp.refused is False
    assert "20 days" in chat_resp.answer
    assert chat_resp.citations

    oos_resp = svc.chat(proj.project_id, "Does the company pay in bitcoin?")
    assert oos_resp.refused is True

    # Verify Markdown & artifact exports
    md = render_report_markdown(finished.final_report)
    assert "ForgeAI Final Evaluation Report" in md
    exported = export_project_artifacts(finished, tmp_path / "exported")
    assert "final_report_md" in exported
    assert Path(exported["final_report_json"]).exists()
