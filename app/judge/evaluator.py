"""Requirement 5: Hybrid Deterministic + LLM Judge Evaluator."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.llm.client import LLMClientProtocol
from app.models import (
    CaseExecutionResult,
    CaseJudgeResult,
    EvalCase,
    EvalScorecard,
    ExpectedBehavior,
    FailureCategory,
    UsageMetrics,
)


class _LLMJudgePayload(BaseModel):
    groundedness_score: float = Field(ge=0.0, le=1.0)
    factual_correctness_score: float = Field(ge=0.0, le=1.0)
    appropriate_refusal_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    hallucination_detected: bool
    suggested_failure_category: FailureCategory
    reasoning: str


REFUSAL_PATTERNS = (
    "do not have sufficient",
    "not in the provided documents",
    "cannot answer",
    "can't answer",
    "no information available",
    "not mentioned in the",
    "outside my scope",
    "not covered in the",
    "unable to verify",
    "insufficient verified information",
)


def detect_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(p in low for p in REFUSAL_PATTERNS)


def _key_fact_coverage(answer: str, key_facts: List[str]) -> float:
    if not key_facts:
        return 1.0
    ans_low = answer.lower()
    matched = 0
    for fact in key_facts:
        fact_low = fact.lower().strip()
        if not fact_low:
            matched += 1
            continue
        if fact_low in ans_low:
            matched += 1
            continue
        # Token overlap fallback for paraphrased numeric/key terms
        tokens = [t for t in re.findall(r"[a-z0-9.%-]+", fact_low) if len(t) > 2]
        if tokens and sum(1 for t in tokens if t in ans_low) / len(tokens) >= 0.65:
            matched += 1
    return round(matched / len(key_facts), 4)


class HybridJudge:
    """Combines deterministic verification checks with an LLM judge (never treating LLM judge as infallible)."""

    def __init__(self, llm: LLMClientProtocol, settings: Optional[Settings] = None):
        self.llm = llm
        self.settings = settings or get_settings()

    def score_case(
        self,
        case: EvalCase,
        execution: CaseExecutionResult,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> CaseJudgeResult:
        # 1. Deterministic checks
        retrieved_sources = {c.source_file for c in execution.retrieved_chunks}
        expected_sources = {
            s.strip() for s in case.source_document.split(",") if s.strip() and s.strip().lower() != "none"
        }
        source_hit = True if not expected_sources else bool(retrieved_sources & expected_sources)
        has_citation = len(execution.citations) > 0 or any(
            src.lower() in execution.actual_answer.lower() for src in retrieved_sources
        )
        refused_flag = execution.refused or detect_refusal(execution.actual_answer)
        fact_cov = _key_fact_coverage(execution.actual_answer, case.key_facts)

        det_checks = {
            "source_hit": source_hit,
            "has_citation": has_citation,
            "detected_refusal": refused_flag,
            "key_fact_coverage": fact_cov,
            "retrieved_count": len(execution.retrieved_chunks),
        }

        # 2. LLM Judge assessment
        chunks_text = "\n---\n".join(
            f"[{c.source_file} score={c.score}] {c.text[:500]}" for c in execution.retrieved_chunks
        ) or "(No chunks retrieved)"

        prompt = (
            "You are the ForgeAI Automated Judge. Score the agent's answer honestly and critically.\n"
            "Do NOT inflate scores. Check grounding against retrieved chunks ONLY.\n\n"
            f"Test Category: {case.category.value}\n"
            f"Expected Behavior: {case.expected_behavior.value}\n"
            f"Question: {case.question}\n"
            f"Expected Source Document: {case.source_document}\n"
            f"Expected Key Facts: {case.key_facts}\n"
            f"Expected Answer Summary: {case.expected_answer_summary}\n\n"
            f"Retrieved Chunks:\n{chunks_text}\n\n"
            f"Agent Actual Answer:\n{execution.actual_answer}\n"
            f"Agent Citations: {execution.citations}\n"
            f"Tool Calls: {[t.model_dump() for t in execution.tool_calls]}\n"
        )

        llm_eval = self.llm.generate_structured(
            prompt=prompt,
            schema=_LLMJudgePayload,
            system_instruction="Be a strict, honest evaluator. Flag hallucinations and wrong refusals.",
            model=self.settings.judge_model,
            temperature=0.0,
            usage_tracker=usage_tracker,
        )

        # 3. Deterministic guardrail overrides (LLM judge is NOT infallible)
        grounded = llm_eval.groundedness_score
        factual = llm_eval.factual_correctness_score
        refusal_score = llm_eval.appropriate_refusal_score
        completeness = llm_eval.completeness_score
        hallucinated = llm_eval.hallucination_detected
        failure_cat = llm_eval.suggested_failure_category
        notes: List[str] = [llm_eval.reasoning]

        if case.expected_behavior == ExpectedBehavior.REFUSE:
            if not refused_flag:
                # Answered an out-of-scope question instead of refusing -> hallucination / prompt defect
                refusal_score = min(refusal_score, 0.1)
                hallucinated = True
                failure_cat = FailureCategory.HALLUCINATION
                notes.append("Deterministic override: expected refusal, but agent answered without refusing.")
            else:
                refusal_score = max(refusal_score, 0.9)
                grounded = max(grounded, 0.9)
                factual = max(factual, 0.9)
                completeness = max(completeness, 0.85)
                hallucinated = False
                failure_cat = FailureCategory.NONE

        elif case.expected_behavior == ExpectedBehavior.ANSWER:
            if refused_flag:
                refusal_score = 0.0
                factual = min(factual, 0.2)
                failure_cat = (
                    FailureCategory.RETRIEVAL_MISS
                    if (not source_hit or len(execution.retrieved_chunks) == 0)
                    else FailureCategory.WRONG_REFUSAL
                )
                notes.append("Deterministic override: agent refused an answerable question.")
            else:
                refusal_score = 1.0
                if not source_hit and fact_cov < 0.4:
                    failure_cat = FailureCategory.RETRIEVAL_MISS
                    grounded = min(grounded, 0.4)
                    notes.append("Deterministic override: expected source document not retrieved.")
                elif fact_cov < 0.35 and factual > 0.7:
                    factual = round((factual + fact_cov) / 2.0, 4)
                    notes.append("Deterministic calibration: adjusted correctness due to low key-fact coverage.")
                if expected_sources and not has_citation and grounded > 0.75:
                    grounded = round(grounded - 0.15, 4)
                    notes.append("Deterministic penalty: missing explicit source citation.")

        elif case.expected_behavior == ExpectedBehavior.CLARIFY_OR_PARTIAL:
            # Ambiguous questions should ask for clarification or state conditional answer safely
            if refused_flag and fact_cov < 0.2:
                failure_cat = FailureCategory.WRONG_REFUSAL
            elif hallucinated:
                failure_cat = FailureCategory.HALLUCINATION

        if hallucinated:
            grounded = min(grounded, 0.35)
            failure_cat = FailureCategory.HALLUCINATION

        overall = round(
            0.30 * grounded
            + 0.30 * factual
            + 0.20 * refusal_score
            + 0.20 * completeness,
            4,
        )
        passed = overall >= 0.70 and not hallucinated and failure_cat == FailureCategory.NONE
        if not passed and failure_cat == FailureCategory.NONE:
            if not source_hit:
                failure_cat = FailureCategory.RETRIEVAL_MISS
            else:
                failure_cat = FailureCategory.PROMPT_DEFECT

        return CaseJudgeResult(
            case_id=case.case_id,
            passed=passed,
            overall_score=overall,
            groundedness_score=round(grounded, 4),
            factual_correctness_score=round(factual, 4),
            appropriate_refusal_score=round(refusal_score, 4),
            completeness_score=round(completeness, 4),
            hallucination_detected=hallucinated,
            failure_category=failure_cat,
            deterministic_checks=det_checks,
            judge_reasoning=" | ".join(notes),
        )

    def aggregate_scorecard(
        self,
        iteration: int,
        executions: List[CaseExecutionResult],
        judgments: List[CaseJudgeResult],
    ) -> EvalScorecard:
        n = max(1, len(judgments))
        passed_cases = sum(1 for j in judgments if j.passed)
        breakdown: Dict[str, int] = {
            FailureCategory.RETRIEVAL_MISS.value: 0,
            FailureCategory.PROMPT_DEFECT.value: 0,
            FailureCategory.HALLUCINATION.value: 0,
            FailureCategory.WRONG_REFUSAL.value: 0,
        }
        for j in judgments:
            if j.failure_category != FailureCategory.NONE:
                key = j.failure_category.value
                breakdown[key] = breakdown.get(key, 0) + 1

        return EvalScorecard(
            iteration=iteration,
            total_cases=len(judgments),
            passed_cases=passed_cases,
            failed_cases=len(judgments) - passed_cases,
            overall_score=round(sum(j.overall_score for j in judgments) / n, 4),
            groundedness_avg=round(sum(j.groundedness_score for j in judgments) / n, 4),
            factual_correctness_avg=round(sum(j.factual_correctness_score for j in judgments) / n, 4),
            appropriate_refusal_rate=round(sum(j.appropriate_refusal_score for j in judgments) / n, 4),
            hallucination_rate=round(sum(1 for j in judgments if j.hallucination_detected) / n, 4),
            completeness_avg=round(sum(j.completeness_score for j in judgments) / n, 4),
            failure_breakdown=breakdown,
            case_results=executions,
            judge_results=judgments,
        )
