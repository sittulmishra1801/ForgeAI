"""Requirement 6: Critic & Optimizer Loop (max 3 iterations, targeted fixes, honest logging)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.document_processing.chunker import chunk_documents
from app.evaluation.generator import EvalCase
from app.judge.evaluator import HybridJudge
from app.llm.client import BudgetExceededError, LLMClientProtocol
from app.models import (
    AgentDefinition,
    EvalDataset,
    EvalScorecard,
    FailureCategory,
    IterationLog,
    OptimizationFix,
    ParsedDocument,
    UsageMetrics,
)
from app.chat_runner.runner import AgentChatRunner
from app.retrieval.embeddings import EmbedderProtocol
from app.retrieval.vector_store import FaissVectorStore


class _TargetedFixPlan(BaseModel):
    diagnosed_issues: List[str] = Field(min_length=1)
    prompt_patch_instruction: Optional[str] = None
    increase_top_k_by: int = Field(default=0, ge=0, le=5)
    lower_similarity_threshold_by: float = Field(default=0.0, ge=0.0, le=0.15)
    increase_keyword_boost_by: float = Field(default=0.0, ge=0.0, le=0.15)
    adjust_chunk_size_to: Optional[int] = Field(default=None, ge=300, le=1500)
    rationale: str


def evaluate_agent_once(
    project_id: str,
    agent_def: AgentDefinition,
    dataset: EvalDataset,
    vector_store: FaissVectorStore,
    uploads_dir: Path,
    llm: LLMClientProtocol,
    judge: HybridJudge,
    iteration: int,
    settings: Optional[Settings] = None,
    usage_tracker: Optional[UsageMetrics] = None,
    system_prompt_override: Optional[str] = None,
) -> EvalScorecard:
    """Execute every test case in dataset and aggregate judge scores."""
    runner = AgentChatRunner(
        agent_def=agent_def,
        vector_store=vector_store,
        uploads_dir=uploads_dir,
        llm=llm,
        settings=settings,
    )
    executions = []
    judgments = []
    for case in dataset.cases:
        exec_res = runner.run_eval_case(
            project_id=project_id,
            case=case,
            usage_tracker=usage_tracker,
            system_prompt_override=system_prompt_override,
        )
        judge_res = judge.score_case(case=case, execution=exec_res, usage_tracker=usage_tracker)
        executions.append(exec_res)
        judgments.append(judge_res)
    return judge.aggregate_scorecard(iteration=iteration, executions=executions, judgments=judgments)


class CriticOptimizer:
    """Diagnoses evaluation failures and applies surgical fixes up to max 3 iterations."""

    def __init__(self, llm: LLMClientProtocol, settings: Optional[Settings] = None):
        self.llm = llm
        self.settings = settings or get_settings()

    def _diagnose_and_plan(
        self,
        agent_def: AgentDefinition,
        scorecard: EvalScorecard,
        dataset: EvalDataset,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> _TargetedFixPlan:
        case_map: Dict[str, EvalCase] = {c.case_id: c for c in dataset.cases}
        exec_map = {e.case_id: e for e in scorecard.case_results}
        failed = [j for j in scorecard.judge_results if not j.passed]

        failure_lines = []
        for j in failed[:12]:
            case = case_map.get(j.case_id)
            ex = exec_map.get(j.case_id)
            failure_lines.append(
                f"- [{j.case_id}] category={case.category.value if case else '?'} | "
                f"failure={j.failure_category.value} | score={j.overall_score}\n"
                f"  Q: {case.question if case else ''}\n"
                f"  Expected: {case.expected_behavior.value if case else ''} / facts={case.key_facts if case else []}\n"
                f"  Actual: {(ex.actual_answer[:250] if ex else '')}\n"
                f"  Judge Reason: {j.judge_reasoning[:250]}"
            )

        prompt = (
            "You are the ForgeAI Critic & Optimizer. Analyze the failed test cases below and propose "
            "ONLY targeted, minimal fixes to address the root causes. Do NOT rewrite the entire agent blindly.\n\n"
            "Guidelines by failure category:\n"
            "- retrieval_miss -> increase_top_k_by (1-3), lower_similarity_threshold_by (0.03-0.08), "
            "increase_keyword_boost_by (0.05-0.10), or adjust_chunk_size_to if chunks are too coarse/fine.\n"
            "- hallucination -> provide a concise prompt_patch_instruction reinforcing strict refusal when "
            "evidence is absent.\n"
            "- wrong_refusal -> provide a concise prompt_patch_instruction clarifying when the agent MUST answer "
            "from partial/retrieved context instead of refusing.\n"
            "- prompt_defect -> provide a concise prompt_patch_instruction fixing citation, completeness, or "
            "ambiguous-query handling.\n\n"
            f"Current Retrieval Config: {agent_def.retrieval.model_dump()}\n"
            f"Current Chunking Config: {agent_def.chunking.model_dump()}\n"
            f"Failure Breakdown: {scorecard.failure_breakdown}\n\n"
            f"Failed Cases:\n" + "\n".join(failure_lines)
        )
        return self.llm.generate_structured(
            prompt=prompt,
            schema=_TargetedFixPlan,
            system_instruction="Propose surgical, evidence-backed fixes as strict JSON.",
            model=self.settings.factory_model,
            temperature=0.1,
            usage_tracker=usage_tracker,
        )

    def _apply_targeted_fixes(
        self,
        agent_def: AgentDefinition,
        plan: _TargetedFixPlan,
        scorecard: EvalScorecard,
        parsed_docs: List[ParsedDocument],
        vector_store: FaissVectorStore,
        processed_dir: Path,
        embedder: EmbedderProtocol,
    ) -> Tuple[AgentDefinition, FaissVectorStore, List[OptimizationFix]]:
        updated = agent_def.model_copy(deep=True)
        fixes: List[OptimizationFix] = []
        failed_judgments = [j for j in scorecard.judge_results if not j.passed]
        failed_ids = [j.case_id for j in failed_judgments]
        cats = sorted({j.failure_category.value for j in failed_judgments})

        # 1. Targeted retrieval tuning
        if (
            plan.increase_top_k_by > 0
            or plan.lower_similarity_threshold_by > 0
            or plan.increase_keyword_boost_by > 0
        ):
            old_r = updated.retrieval.model_copy()
            updated.retrieval.top_k = min(15, updated.retrieval.top_k + plan.increase_top_k_by)
            updated.retrieval.similarity_threshold = round(
                max(0.05, updated.retrieval.similarity_threshold - plan.lower_similarity_threshold_by),
                3,
            )
            updated.retrieval.hybrid_keyword_boost = round(
                min(0.45, updated.retrieval.hybrid_keyword_boost + plan.increase_keyword_boost_by),
                3,
            )
            fixes.append(
                OptimizationFix(
                    target_component="retrieval_config",
                    diagnosis="; ".join(plan.diagnosed_issues[:2]),
                    change_summary=(
                        f"top_k {old_r.top_k}->{updated.retrieval.top_k}, "
                        f"threshold {old_r.similarity_threshold}->{updated.retrieval.similarity_threshold}, "
                        f"keyword_boost {old_r.hybrid_keyword_boost}->{updated.retrieval.hybrid_keyword_boost}"
                    ),
                    addressed_case_ids=[
                        j.case_id
                        for j in failed_judgments
                        if j.failure_category == FailureCategory.RETRIEVAL_MISS
                    ]
                    or failed_ids,
                    failure_categories_targeted=[FailureCategory.RETRIEVAL_MISS.value],
                    applied_changes=updated.retrieval.model_dump(),
                )
            )

        # 2. Targeted chunking rebuild (only if chunk size materially changed)
        new_store = vector_store
        if (
            plan.adjust_chunk_size_to is not None
            and abs(plan.adjust_chunk_size_to - updated.chunking.chunk_size) >= 100
        ):
            old_size = updated.chunking.chunk_size
            updated.chunking.chunk_size = plan.adjust_chunk_size_to
            updated.chunking.chunk_overlap = min(
                updated.chunking.chunk_overlap, updated.chunking.chunk_size // 4
            )
            new_chunks = chunk_documents(parsed_docs, updated.chunking)
            new_store = FaissVectorStore(embedder=embedder)
            new_store.build(new_chunks)
            new_store.save(processed_dir)
            fixes.append(
                OptimizationFix(
                    target_component="chunking_and_index",
                    diagnosis="Chunk granularity adjusted to reduce missed facts or noisy context.",
                    change_summary=f"chunk_size {old_size}->{updated.chunking.chunk_size}, rebuilt FAISS index ({len(new_chunks)} chunks)",
                    addressed_case_ids=failed_ids,
                    failure_categories_targeted=[FailureCategory.RETRIEVAL_MISS.value],
                    applied_changes=updated.chunking.model_dump(),
                )
            )

        # 3. Targeted prompt patch (append surgical refinement rather than regenerating blindly)
        if plan.prompt_patch_instruction and plan.prompt_patch_instruction.strip():
            patch = plan.prompt_patch_instruction.strip()
            if patch not in updated.system_prompt:
                updated.system_prompt = (
                    f"{updated.system_prompt.rstrip()}\n\n"
                    f"[Targeted Refinement]\n- {patch}"
                )
                fixes.append(
                    OptimizationFix(
                        target_component="system_prompt",
                        diagnosis=plan.rationale,
                        change_summary=f"Appended targeted instruction: {patch[:180]}",
                        addressed_case_ids=failed_ids,
                        failure_categories_targeted=cats,
                        applied_changes={"appended_instruction": patch},
                    )
                )

        # Fallback safeguard if planner returned all no-ops despite failures
        if not fixes and failed_judgments:
            old_k = updated.retrieval.top_k
            updated.retrieval.top_k = min(12, old_k + 2)
            patch = "Double-check all retrieved sources before refusing, cite exact filenames, and refuse only when no supporting facts exist."
            updated.system_prompt = f"{updated.system_prompt.rstrip()}\n\n[Targeted Refinement]\n- {patch}"
            fixes.append(
                OptimizationFix(
                    target_component="retrieval_and_prompt",
                    diagnosis="; ".join(plan.diagnosed_issues),
                    change_summary=f"Expanded top_k {old_k}->{updated.retrieval.top_k} and tightened grounding guardrail.",
                    addressed_case_ids=failed_ids,
                    failure_categories_targeted=cats,
                    applied_changes={"top_k": updated.retrieval.top_k, "appended_instruction": patch},
                )
            )

        return updated, new_store, fixes

    def optimize(
        self,
        project_id: str,
        initial_agent: AgentDefinition,
        initial_scorecard: EvalScorecard,
        dataset: EvalDataset,
        parsed_docs: List[ParsedDocument],
        vector_store: FaissVectorStore,
        processed_dir: Path,
        uploads_dir: Path,
        embedder: EmbedderProtocol,
        judge: HybridJudge,
        usage_tracker: Optional[UsageMetrics] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[AgentDefinition, FaissVectorStore, List[EvalScorecard], List[IterationLog]]:
        """Run up to max 3 targeted optimization iterations."""
        max_iters = min(3, max(1, self.settings.max_optimization_iterations))
        scorecards: List[EvalScorecard] = [initial_scorecard]
        logs: List[IterationLog] = []
        current_agent = initial_agent
        current_store = vector_store
        current_scorecard = initial_scorecard

        for iteration in range(1, max_iters + 1):
            failed_cases = [j for j in current_scorecard.judge_results if not j.passed]
            if not failed_cases or current_scorecard.overall_score >= 0.99:
                logs.append(
                    IterationLog(
                        iteration=iteration,
                        score_before=current_scorecard.overall_score,
                        score_after=current_scorecard.overall_score,
                        delta=0.0,
                        diagnosed_issues=["No failing test cases remain."],
                        failure_categories=current_scorecard.failure_breakdown,
                        fixes_applied=[],
                        remaining_failed_case_ids=[],
                        stop_reason="All evaluation test cases passed.",
                    )
                )
                break

            if progress_cb:
                progress_cb(f"Optimization iteration {iteration}/{max_iters}: diagnosing {len(failed_cases)} failures")

            try:
                plan = self._diagnose_and_plan(
                    agent_def=current_agent,
                    scorecard=current_scorecard,
                    dataset=dataset,
                    usage_tracker=usage_tracker,
                )
                candidate_agent, candidate_store, fixes = self._apply_targeted_fixes(
                    agent_def=current_agent,
                    plan=plan,
                    scorecard=current_scorecard,
                    parsed_docs=parsed_docs,
                    vector_store=current_store,
                    processed_dir=processed_dir,
                    embedder=embedder,
                )
                new_scorecard = evaluate_agent_once(
                    project_id=project_id,
                    agent_def=candidate_agent,
                    dataset=dataset,
                    vector_store=candidate_store,
                    uploads_dir=uploads_dir,
                    llm=self.llm,
                    judge=judge,
                    iteration=iteration,
                    settings=self.settings,
                    usage_tracker=usage_tracker,
                )
            except BudgetExceededError as exc:
                logs.append(
                    IterationLog(
                        iteration=iteration,
                        score_before=current_scorecard.overall_score,
                        score_after=current_scorecard.overall_score,
                        delta=0.0,
                        diagnosed_issues=["Stopped early due to configured budget enforcement."],
                        failure_categories=current_scorecard.failure_breakdown,
                        fixes_applied=[],
                        remaining_failed_case_ids=[j.case_id for j in failed_cases],
                        stop_reason=str(exc),
                    )
                )
                break

            delta = round(new_scorecard.overall_score - current_scorecard.overall_score, 4)
            stop_reason: Optional[str] = None

            # Keep candidate only if it does not regress; otherwise log honestly and stop
            if new_scorecard.overall_score >= current_scorecard.overall_score:
                current_agent = candidate_agent
                current_store = candidate_store
                scorecards.append(new_scorecard)
                next_failed = [j.case_id for j in new_scorecard.judge_results if not j.passed]
                score_after = new_scorecard.overall_score
                current_scorecard = new_scorecard
            else:
                # Honest reporting: keep previous better agent, record regressed score
                scorecards.append(new_scorecard)
                next_failed = [j.case_id for j in current_scorecard.judge_results if not j.passed]
                score_after = new_scorecard.overall_score
                stop_reason = (
                    f"Iteration {iteration} did not improve score ({score_after} < {current_scorecard.overall_score}); "
                    "reverted to best configuration."
                )

            if stop_reason is None and iteration < max_iters:
                if not next_failed:
                    stop_reason = "All evaluation test cases passed."
                elif delta < self.settings.min_improvement_delta:
                    stop_reason = (
                        f"Diminishing returns (delta={delta:.4f} < {self.settings.min_improvement_delta:.4f})."
                    )
            elif stop_reason is None and iteration == max_iters:
                stop_reason = f"Reached maximum optimization limit ({max_iters} iterations)."

            logs.append(
                IterationLog(
                    iteration=iteration,
                    score_before=scorecards[-2].overall_score,
                    score_after=score_after,
                    delta=delta,
                    diagnosed_issues=plan.diagnosed_issues,
                    failure_categories=scorecards[-2].failure_breakdown,
                    fixes_applied=fixes,
                    remaining_failed_case_ids=next_failed,
                    stop_reason=stop_reason,
                )
            )

            if stop_reason and (
                "Diminishing returns" in stop_reason
                or "passed" in stop_reason
                or "reverted" in stop_reason
            ):
                break

        return current_agent, current_store, scorecards, logs
