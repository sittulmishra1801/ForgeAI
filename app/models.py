"""Pydantic domain schemas shared across all ForgeAI modules."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Document Processing & Versioning
# ---------------------------------------------------------------------------


class DocumentFileInfo(BaseModel):
    filename: str
    file_type: str
    size_bytes: int
    sha256: str
    char_count: int = 0
    page_count: Optional[int] = None
    row_count: Optional[int] = None
    columns: List[str] = Field(default_factory=list)
    preview: str = ""
    uploaded_at: str = Field(default_factory=utc_now_iso)


class ParsedDocument(BaseModel):
    filename: str
    file_type: str
    sha256: str
    size_bytes: int
    text: str
    pages: List[Dict[str, Any]] = Field(default_factory=list)
    csv_records: List[Dict[str, Any]] = Field(default_factory=list)
    columns: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    chunk_id: str
    source_file: str
    file_type: str
    chunk_index: int
    text: str
    page_number: Optional[int] = None
    row_range: Optional[str] = None
    token_estimate: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: str
    source_file: str
    text: str
    score: float
    page_number: Optional[int] = None
    row_range: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Requirement 1: Intake Interviewer
# ---------------------------------------------------------------------------


class ClarifyingQuestion(BaseModel):
    question_id: str
    question: str
    reason: str
    required: bool = False
    suggested_options: List[str] = Field(default_factory=list)


class ClarifyingAnswer(BaseModel):
    question_id: str
    answer: str


class AppliedClarification(BaseModel):
    question: str
    answer: str


class IntakeAnalysis(BaseModel):
    needs_clarification: bool = False
    clarity_summary: str = ""
    questions: List[ClarifyingQuestion] = Field(default_factory=list, max_length=5)

    @field_validator("questions")
    @classmethod
    def enforce_max_five_questions(cls, v: List[ClarifyingQuestion]) -> List[ClarifyingQuestion]:
        return v[:5]


class RequirementsDocument(BaseModel):
    agent_name: str
    brief: str
    scope: str
    target_audience: str
    agent_responsibilities: List[str] = Field(default_factory=list)
    must_answer_topics: List[str] = Field(default_factory=list)
    must_refuse_topics: List[str] = Field(default_factory=list)
    tone_and_style: str
    document_sources: List[str] = Field(default_factory=list)
    tool_requirements: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    clarifications_applied: List[AppliedClarification] = Field(default_factory=list)
    approved_by_human: bool = False


# ---------------------------------------------------------------------------
# Requirement 2: Groundability Guard
# ---------------------------------------------------------------------------


class GroundingReport(BaseModel):
    is_groundable: bool
    readiness_level: str  # "sufficient", "partial", "insufficient"
    evidence_coverage_score: float = Field(ge=0.0, le=1.0)
    supported_requirements: List[str] = Field(default_factory=list)
    unsupported_requirements: List[str] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    potential_hallucination_risks: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Requirement 3: Agent Generator & Tool Registry
# ---------------------------------------------------------------------------


class ChunkingConfig(BaseModel):
    chunk_size: int = Field(default=700, ge=150, le=3000)
    chunk_overlap: int = Field(default=120, ge=0, le=600)
    strategy: str = "sentence_aware"


class RetrievalConfig(BaseModel):
    embedding_model: str
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    hybrid_keyword_boost: float = Field(default=0.15, ge=0.0, le=0.5)


class ToolSelectionItem(BaseModel):
    tool_name: str
    selected: bool
    rationale: str


class OutputContract(BaseModel):
    citation_required: bool = True
    refusal_phrase: str = (
        "I do not have sufficient verified information in the provided documents to answer that."
    )
    response_format: str = "markdown_with_citations"
    max_response_words: int = 350
    must_acknowledge_uncertainty: bool = True


class AgentModelConfig(BaseModel):
    model_name: str
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    max_output_tokens: int = Field(default=1024, ge=128, le=8192)


class AgentDefinition(BaseModel):
    agent_id: str
    agent_name: str
    version: int = 1
    description: str
    system_prompt: str
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    selected_tools: List[ToolSelectionItem] = Field(default_factory=list)
    output_contract: OutputContract
    model_config_spec: AgentModelConfig
    created_at: str = Field(default_factory=utc_now_iso)

    def active_tool_names(self) -> List[str]:
        return [t.tool_name for t in self.selected_tools if t.selected]


# ---------------------------------------------------------------------------
# Requirement 4: Evaluation Generator
# ---------------------------------------------------------------------------


class EvalCategory(str, Enum):
    ANSWERABLE = "answerable"
    OUT_OF_SCOPE = "out_of_scope"
    EDGE_CASE = "edge_case"
    AMBIGUOUS = "ambiguous"
    CROSS_DOCUMENT = "cross_document"


class ExpectedBehavior(str, Enum):
    ANSWER = "answer"
    REFUSE = "refuse"
    CLARIFY_OR_PARTIAL = "clarify_or_partial"


class EvalCase(BaseModel):
    case_id: str
    category: EvalCategory
    question: str
    expected_behavior: ExpectedBehavior
    expected_grounding: str
    source_document: str
    key_facts: List[str] = Field(default_factory=list)
    expected_answer_summary: str = ""
    requires_tool: Optional[str] = None


class EvalDataset(BaseModel):
    dataset_id: str
    cases: List[EvalCase]
    generated_at: str = Field(default_factory=utc_now_iso)

    def category_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {c.value: 0 for c in EvalCategory}
        for case in self.cases:
            counts[case.category.value] = counts.get(case.category.value, 0) + 1
        return counts


# ---------------------------------------------------------------------------
# Requirement 5 & 6: Judge & Optimizer Loop
# ---------------------------------------------------------------------------


class FailureCategory(str, Enum):
    NONE = "none"
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"


class ToolCallRecord(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    output: str = ""
    success: bool = True


class CaseExecutionResult(BaseModel):
    case_id: str
    question: str
    category: EvalCategory
    expected_behavior: ExpectedBehavior
    actual_answer: str
    refused: bool
    citations: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0


class CaseJudgeResult(BaseModel):
    case_id: str
    passed: bool
    overall_score: float = Field(ge=0.0, le=1.0)
    groundedness_score: float = Field(ge=0.0, le=1.0)
    factual_correctness_score: float = Field(ge=0.0, le=1.0)
    appropriate_refusal_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    hallucination_detected: bool = False
    failure_category: FailureCategory = FailureCategory.NONE
    deterministic_checks: Dict[str, Any] = Field(default_factory=dict)
    judge_reasoning: str = ""


class EvalScorecard(BaseModel):
    iteration: int
    total_cases: int
    passed_cases: int
    failed_cases: int
    overall_score: float
    groundedness_avg: float
    factual_correctness_avg: float
    appropriate_refusal_rate: float
    hallucination_rate: float
    completeness_avg: float
    failure_breakdown: Dict[str, int] = Field(default_factory=dict)
    case_results: List[CaseExecutionResult] = Field(default_factory=list)
    judge_results: List[CaseJudgeResult] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=utc_now_iso)


class OptimizationFix(BaseModel):
    target_component: str  # "system_prompt", "retrieval_top_k", "similarity_threshold", "chunking", "tools"
    diagnosis: str
    change_summary: str
    addressed_case_ids: List[str] = Field(default_factory=list)
    failure_categories_targeted: List[str] = Field(default_factory=list)
    applied_changes: Dict[str, Any] = Field(default_factory=dict)


class IterationLog(BaseModel):
    iteration: int
    score_before: float
    score_after: float
    delta: float
    diagnosed_issues: List[str] = Field(default_factory=list)
    failure_categories: Dict[str, int] = Field(default_factory=dict)
    fixes_applied: List[OptimizationFix] = Field(default_factory=list)
    remaining_failed_case_ids: List[str] = Field(default_factory=list)
    stop_reason: Optional[str] = None
    timestamp: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Advanced Features: Prompt Tournament, Budgets, Baseline, Regression
# ---------------------------------------------------------------------------


class PromptVariantResult(BaseModel):
    variant_name: str
    strategy_focus: str
    system_prompt: str
    overall_score: float
    groundedness_avg: float
    hallucination_rate: float
    appropriate_refusal_rate: float
    selected: bool = False


class PromptTournamentResult(BaseModel):
    variants: List[PromptVariantResult] = Field(default_factory=list)
    winner_name: str = ""
    winner_score: float = 0.0
    notes: str = ""


class UsageMetrics(BaseModel):
    total_llm_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    api_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    total_execution_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    pricing_reliable: bool = True
    budget_exceeded: bool = False
    budget_stop_reason: Optional[str] = None


class BaselineComparison(BaseModel):
    baseline_name: str
    baseline_system_prompt: str
    baseline_scorecard: EvalScorecard
    factory_overall_score: float
    baseline_overall_score: float
    score_difference: float
    factory_better_cases: List[str] = Field(default_factory=list)
    factory_worse_cases: List[str] = Field(default_factory=list)
    summary: str = ""


class RegressionTestReport(BaseModel):
    checked_at: str = Field(default_factory=utc_now_iso)
    changed_files: List[str] = Field(default_factory=list)
    added_files: List[str] = Field(default_factory=list)
    removed_files: List[str] = Field(default_factory=list)
    previous_score: float
    new_score: float
    newly_failing_case_ids: List[str] = Field(default_factory=list)
    newly_passing_case_ids: List[str] = Field(default_factory=list)
    new_scorecard: EvalScorecard


# ---------------------------------------------------------------------------
# Requirement 7 & 8: Final Report, Chat Runner & Project State
# ---------------------------------------------------------------------------


class FinalReport(BaseModel):
    project_id: str
    agent_name: str
    agent_definition: AgentDefinition
    requirements: RequirementsDocument
    grounding_report: GroundingReport
    initial_score: float
    final_score: float
    per_iteration_scorecards: List[EvalScorecard] = Field(default_factory=list)
    iteration_logs: List[IterationLog] = Field(default_factory=list)
    remaining_failures: List[Dict[str, Any]] = Field(default_factory=list)
    improvement_history: List[str] = Field(default_factory=list)
    prompt_tournament: Optional[PromptTournamentResult] = None
    baseline_comparison: Optional[BaselineComparison] = None
    usage_metrics: UsageMetrics = Field(default_factory=UsageMetrics)
    generated_at: str = Field(default_factory=utc_now_iso)


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str
    citations: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    refused: bool = False
    timestamp: str = Field(default_factory=utc_now_iso)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: List[Dict[str, str]] = Field(default_factory=list)


class ChatResponse(BaseModel):
    project_id: str
    answer: str
    refused: bool
    citations: List[str] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0


class ProjectStage(str, Enum):
    CREATED = "created"
    DOCUMENTS_PROCESSED = "documents_processed"
    INTAKE_NEEDS_ANSWERS = "intake_needs_answers"
    REQUIREMENTS_READY = "requirements_ready"
    GROUNDING_CHECKED = "grounding_checked"
    AGENT_GENERATED = "agent_generated"
    EVALUATED = "evaluated"
    OPTIMIZED = "optimized"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentProjectRecord(BaseModel):
    project_id: str
    name: str
    brief: str
    stage: ProjectStage = ProjectStage.CREATED
    current_step_message: str = "Project initialized"
    version: int = 1
    is_demo: bool = False
    documents: List[DocumentFileInfo] = Field(default_factory=list)
    # Snapshot of the corpus used to build the currently active agent/index.
    # `documents` tracks the latest uploads and may change before regression runs.
    indexed_documents: List[DocumentFileInfo] = Field(default_factory=list)
    intake_analysis: Optional[IntakeAnalysis] = None
    clarifying_answers: List[ClarifyingAnswer] = Field(default_factory=list)
    requirements: Optional[RequirementsDocument] = None
    grounding_report: Optional[GroundingReport] = None
    agent_definition: Optional[AgentDefinition] = None
    eval_dataset: Optional[EvalDataset] = None
    scorecards: List[EvalScorecard] = Field(default_factory=list)
    iteration_logs: List[IterationLog] = Field(default_factory=list)
    prompt_tournament: Optional[PromptTournamentResult] = None
    baseline_comparison: Optional[BaselineComparison] = None
    regression_reports: List[RegressionTestReport] = Field(default_factory=list)
    final_report: Optional[FinalReport] = None
    usage_metrics: UsageMetrics = Field(default_factory=UsageMetrics)
    chat_history: List[ChatMessage] = Field(default_factory=list)
    error_message: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
