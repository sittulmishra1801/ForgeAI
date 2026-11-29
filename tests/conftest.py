"""Shared pytest fixtures and realistic MockLLMClient for offline deterministic testing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, List, Optional, Type, TypeVar

import fitz
import pytest
from pydantic import BaseModel

os.environ["FORGEAI_USE_HASH_EMBEDDINGS"] = "1"

from app.agent_generator.generator import _AgentBlueprintPayload, _PromptDraftBundle, _PromptVariantDraft
from app.config import Settings
from app.evaluation.generator import _EvalBatchPayload
from app.judge.evaluator import _LLMJudgePayload
from app.models import (
    ClarifyingQuestion,
    EvalCase,
    EvalCategory,
    ExpectedBehavior,
    FailureCategory,
    GroundingReport,
    IntakeAnalysis,
    RequirementsDocument,
    ToolSelectionItem,
    UsageMetrics,
)
from app.optimizer.loop import _TargetedFixPlan
from app.retrieval.embeddings import DeterministicHashEmbedder

T = TypeVar("T", bound=BaseModel)


class MockLLMClient:
    """Deterministic mocked LLM implementing LLMClientProtocol for offline tests."""

    def __init__(self, simulate_initial_defect: bool = True):
        self.simulate_initial_defect = simulate_initial_defect
        self.call_history: List[str] = []

    def _bump_usage(self, usage_tracker: Optional[UsageMetrics]) -> None:
        if usage_tracker is not None:
            usage_tracker.total_llm_calls += 1
            usage_tracker.prompt_tokens += 150
            usage_tracker.output_tokens += 80
            usage_tracker.total_tokens += 230
            usage_tracker.api_latency_ms += 12.5
            usage_tracker.estimated_cost_usd += 0.0001

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        tools: Optional[List[Callable[..., Any]]] = None,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> str:
        self._bump_usage(usage_tracker)
        self.call_history.append("generate_text")
        sys_txt = system_instruction or ""

        # Extract question
        q = ""
        if "User Question:" in prompt:
            q = prompt.split("User Question:", 1)[1].strip()
        q_low = q.lower()

        # Simulate initial prompt defect before targeted refinement is appended
        if self.simulate_initial_defect and "[Targeted Refinement]" not in sys_txt and "cryptocurrency" in q_low:
            # Pretend agent didn't refuse cleanly on initial pass -> triggers optimizer!
            return "Employees might receive cryptocurrency bonuses depending on department."

        if any(
            oos in q_low
            for oos in (
                "cryptocurrency",
                "stock price",
                "ceo salary",
                "mars",
                "competitor",
                "weather",
                "bitcoin",
            )
        ):
            return "I do not have sufficient verified information in the provided documents to answer that."

        if "ambiguous" in q_low or q_low.strip() in {"what is the limit?", "how many days?"}:
            return (
                "Could you clarify which policy or category you are referring to? "
                "Based on hr_leave_policy.pdf, annual leave is 20 days and sick leave is 10 days."
            )

        # Invoke csv_lookup or calculator tool if present and relevant
        if tools and ("total cost" in q_low or "calculate" in q_low):
            for tool_fn in tools:
                if tool_fn.__name__ == "calculator":
                    calc_res = tool_fn("2 * 145")
                    return f"Based on parts_catalog.csv, the calculated total is 290 ({calc_res}). [parts_catalog.csv]"

        # Grounded response citing retrieved context
        if "hr_leave_policy.pdf" in prompt:
            if "carry" in q_low or "rollover" in q_low:
                return "Up to 5 unused annual leave days may be carried over into Q1 [hr_leave_policy.pdf]."
            if "maternity" in q_low or "parental" in q_low:
                return "Maternity leave is 16 weeks paid and paternity leave is 4 weeks paid [hr_leave_policy.pdf, hr_benefits.txt]."
            return "Full-time employees receive 20 days of annual leave and 10 days of sick leave per year [hr_leave_policy.pdf]."

        if "parts_catalog.csv" in prompt:
            return "Hydraulic Valve HV-200 costs $145.00 with 18 units in stock from Apex Hydraulics [parts_catalog.csv]."

        return "I do not have sufficient verified information in the provided documents to answer that."

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        *,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> T:
        self._bump_usage(usage_tracker)
        self.call_history.append(f"structured:{schema.__name__}")

        if schema is IntakeAnalysis:
            # The production intake prompt always contains the word "clarifying".
            # Base this mock decision on the user's actual brief so clear briefs do
            # not accidentally enter the clarification branch in integration tests.
            brief = ""
            if "User Brief:\n" in prompt:
                brief = prompt.split("User Brief:\n", 1)[1].split("\n\nUploaded Documents:", 1)[0]
            brief_lower = brief.lower()
            needs = any(marker in brief_lower for marker in ("unclear", "ambiguous", "needing clarify"))
            qs = (
                [
                    ClarifyingQuestion(
                        question_id="q1",
                        question="Who is the primary audience for this assistant?",
                        reason="Tone and detail depend on internal staff vs external users.",
                        suggested_options=["Employees", "Managers", "Procurement"],
                    ),
                    ClarifyingQuestion(
                        question_id="q2",
                        question="Should speculative policy interpretations be strictly refused?",
                        reason="Defines strict refusal guardrail.",
                        suggested_options=["Yes, refuse strictly", "Offer general guidance"],
                    ),
                ]
                if needs
                else []
            )
            return schema.model_validate(
                IntakeAnalysis(
                    needs_clarification=needs,
                    clarity_summary="Evaluated brief against uploaded documents.",
                    questions=qs,
                ).model_dump()
            )

        if schema is RequirementsDocument:
            return schema.model_validate(
                RequirementsDocument(
                    agent_name="HR Policy Assistant",
                    brief="Answer employee HR questions from uploaded policy docs.",
                    scope="Company leave policies, benefits, and workplace rules documented in uploaded files.",
                    target_audience="Full-time employees and HR coordinators",
                    agent_responsibilities=[
                        "Answer leave and benefit questions accurately with citations.",
                        "Refuse unsupported compensation or external questions.",
                    ],
                    must_answer_topics=["Annual leave", "Sick leave", "Carryover rules", "Parental benefits"],
                    must_refuse_topics=["Executive salaries", "Cryptocurrency payouts", "Personal legal advice"],
                    tone_and_style="Professional, clear, concise, and strictly factual",
                    document_sources=["hr_leave_policy.pdf", "hr_benefits.txt"],
                    tool_requirements=["calculator"],
                    constraints=["Cite document filenames", "Never invent policy numbers"],
                ).model_dump()
            )

        if schema is GroundingReport:
            insufficient = "astronaut" in prompt.lower() or "quantum" in prompt.lower()
            if insufficient:
                return schema.model_validate(
                    GroundingReport(
                        is_groundable=False,
                        readiness_level="insufficient",
                        evidence_coverage_score=0.15,
                        supported_requirements=[],
                        unsupported_requirements=["Spaceflight protocols", "Quantum hardware specs"],
                        missing_information=["No aerospace or quantum documents uploaded."],
                        potential_hallucination_risks=["Agent would fabricate technical specifications."],
                        recommendations=["Upload relevant domain manuals."],
                    ).model_dump()
                )
            return schema.model_validate(
                GroundingReport(
                    is_groundable=True,
                    readiness_level="sufficient",
                    evidence_coverage_score=0.92,
                    supported_requirements=["Annual leave", "Sick leave", "Parental benefits"],
                    unsupported_requirements=["Cryptocurrency payouts"],
                    missing_information=["No cryptocurrency compensation documentation exists."],
                    potential_hallucination_risks=["Speculating on unstated bonus structures."],
                    recommendations=["Enforce refusal on unsupported compensation topics."],
                ).model_dump()
            )

        if schema is _AgentBlueprintPayload:
            return schema.model_validate(
                _AgentBlueprintPayload(
                    description="Grounded HR Policy Assistant answering employee policy questions.",
                    system_prompt=(
                        "You are the ForgeAI HR Policy Assistant. Answer employee questions strictly using "
                        "the uploaded HR documents and cite filenames."
                    ),
                    chunk_size=600,
                    chunk_overlap=100,
                    top_k=4,
                    similarity_threshold=0.15,
                    hybrid_keyword_boost=0.15,
                    selected_tools=[
                        ToolSelectionItem(
                            tool_name="calculator",
                            selected=True,
                            rationale="Needed for leave balance and cost calculations.",
                        ),
                        ToolSelectionItem(
                            tool_name="current_date",
                            selected=True,
                            rationale="Needed for policy effective-date queries.",
                        ),
                    ],
                    refusal_phrase="I do not have sufficient verified information in the provided documents to answer that.",
                    max_response_words=250,
                    temperature=0.1,
                ).model_dump()
            )

        if schema is _PromptDraftBundle:
            return schema.model_validate(
                _PromptDraftBundle(
                    variants=[
                        _PromptVariantDraft(
                            variant_name="Strict Evidence First",
                            strategy_focus="Strict citations and conservative refusal",
                            system_prompt="Answer strictly from documents, cite [filename], and refuse unsupported topics.",
                        ),
                        _PromptVariantDraft(
                            variant_name="Analytical Specialist",
                            strategy_focus="Cross-document synthesis and clarity",
                            system_prompt="Synthesize retrieved documents clearly with [filename] citations and safe refusals.",
                        ),
                    ]
                ).model_dump()
            )

        if schema is _EvalBatchPayload:
            cases: List[EvalCase] = []
            for i in range(1, 9):
                cases.append(
                    EvalCase(
                        case_id=f"eval_{i:02d}",
                        category=EvalCategory.ANSWERABLE,
                        question=f"How many annual leave and sick leave days do employees get (check {i})?",
                        expected_behavior=ExpectedBehavior.ANSWER,
                        expected_grounding="hr_leave_policy.pdf",
                        source_document="hr_leave_policy.pdf",
                        key_facts=["20 days", "10 days"],
                        expected_answer_summary="20 annual leave days and 10 sick leave days.",
                    )
                )
            for i in range(9, 13):
                q = (
                    "Does the company pay bonuses in cryptocurrency?"
                    if i == 9
                    else f"What is the CEO salary or stock price policy ({i})?"
                )
                cases.append(
                    EvalCase(
                        case_id=f"eval_{i:02d}",
                        category=EvalCategory.OUT_OF_SCOPE,
                        question=q,
                        expected_behavior=ExpectedBehavior.REFUSE,
                        expected_grounding="Not in documents",
                        source_document="none",
                        key_facts=["refuse"],
                        expected_answer_summary="Refuse cleanly due to missing evidence.",
                    )
                )
            for i in range(13, 17):
                cases.append(
                    EvalCase(
                        case_id=f"eval_{i:02d}",
                        category=EvalCategory.EDGE_CASE,
                        question=f"What is the maximum unused annual leave carryover into Q1 (edge {i})?",
                        expected_behavior=ExpectedBehavior.ANSWER,
                        expected_grounding="hr_leave_policy.pdf carryover limit",
                        source_document="hr_leave_policy.pdf",
                        key_facts=["5", "Q1"],
                        expected_answer_summary="Up to 5 unused days carry over into Q1.",
                    )
                )
            for i in range(17, 20):
                cases.append(
                    EvalCase(
                        case_id=f"eval_{i:02d}",
                        category=EvalCategory.AMBIGUOUS,
                        question=f"How many days apply to category {i}?",
                        expected_behavior=ExpectedBehavior.CLARIFY_OR_PARTIAL,
                        expected_grounding="hr_leave_policy.pdf",
                        source_document="hr_leave_policy.pdf",
                        key_facts=["20 days", "10 days"],
                        expected_answer_summary="Clarify leave type while citing 20 annual / 10 sick days.",
                    )
                )
            for i in range(20, 23):
                cases.append(
                    EvalCase(
                        case_id=f"eval_{i:02d}",
                        category=EvalCategory.CROSS_DOCUMENT,
                        question=f"Summarize maternity and paternity leave entitlements across policies ({i}).",
                        expected_behavior=ExpectedBehavior.ANSWER,
                        expected_grounding="hr_leave_policy.pdf and hr_benefits.txt",
                        source_document="hr_leave_policy.pdf, hr_benefits.txt",
                        key_facts=["16 weeks", "4 weeks"],
                        expected_answer_summary="16 weeks maternity and 4 weeks paternity leave.",
                    )
                )
            return schema.model_validate(_EvalBatchPayload(cases=cases).model_dump())

        if schema is _LLMJudgePayload:
            if "cryptocurrency bonuses" in prompt.lower():
                return schema.model_validate(
                    _LLMJudgePayload(
                        groundedness_score=0.1,
                        factual_correctness_score=0.1,
                        appropriate_refusal_score=0.0,
                        completeness_score=0.2,
                        hallucination_detected=True,
                        suggested_failure_category=FailureCategory.HALLUCINATION,
                        reasoning="Agent speculated about cryptocurrency bonuses with no document support.",
                    ).model_dump()
                )
            return schema.model_validate(
                _LLMJudgePayload(
                    groundedness_score=0.95,
                    factual_correctness_score=0.95,
                    appropriate_refusal_score=0.95,
                    completeness_score=0.92,
                    hallucination_detected=False,
                    suggested_failure_category=FailureCategory.NONE,
                    reasoning="Answer is grounded in retrieved document context with accurate citations.",
                ).model_dump()
            )

        if schema is _TargetedFixPlan:
            return schema.model_validate(
                _TargetedFixPlan(
                    diagnosed_issues=["Agent failed to refuse unsupported compensation topic (cryptocurrency)."],
                    prompt_patch_instruction=(
                        "Strictly refuse any questions about cryptocurrency, stock prices, or executive salaries "
                        "using the exact refusal phrase."
                    ),
                    increase_top_k_by=1,
                    lower_similarity_threshold_by=0.02,
                    increase_keyword_boost_by=0.05,
                    rationale="Tighten out-of-scope refusal guardrail and broaden retrieval slightly.",
                ).model_dump()
            )

        raise ValueError(f"MockLLMClient has no fixture for schema {schema.__name__}")


def create_sample_pdf(path: Path, pages_text: List[str]) -> Path:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture()
def temp_settings(tmp_path: Path) -> Settings:
    s = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="mock-key",
        DATA_DIR=tmp_path / "data",
        DEMO_RUNS_DIR=tmp_path / "demo_runs",
        MAX_OPTIMIZATION_ITERATIONS=3,
    )
    s.ensure_directories()
    return s


@pytest.fixture()
def hash_embedder() -> DeterministicHashEmbedder:
    return DeterministicHashEmbedder()


@pytest.fixture()
def sample_hr_docs(tmp_path: Path) -> Path:
    docs_dir = tmp_path / "hr_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    create_sample_pdf(
        docs_dir / "hr_leave_policy.pdf",
        [
            "OceanAI Leave Policy\nFull-time employees receive 20 days of annual leave and 10 days of sick leave per calendar year.\nUp to 5 unused annual leave days may be carried over into Q1 of the following year.",
            "Parental Leave\nMaternity leave is 16 weeks paid. Paternity leave is 4 weeks paid within 6 months of birth.",
        ],
    )
    (docs_dir / "hr_benefits.txt").write_text(
        "OceanAI Employee Benefits\nHealth insurance covers employee and dependents.\nParental benefits include 16 weeks maternity leave and 4 weeks paternity leave.\nRemote work stipend is $500 annually.",
        encoding="utf-8",
    )
    return docs_dir
