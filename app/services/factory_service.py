"""End-to-end ForgeAI Factory Orchestrator connecting all pipeline stages."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, List, Optional
from uuid import uuid4

from app.agent_generator.generator import AgentGenerator
from app.chat_runner.runner import AgentChatRunner
from app.config import Settings, get_settings
from app.document_processing.chunker import chunk_documents
from app.document_processing.loader import (
    load_directory,
    save_uploaded_bytes,
    sanitize_filename,
    summarize_documents,
)
from app.evaluation.generator import EvaluationGenerator
from app.grounding.guard import GroundabilityGuard
from app.intake.interviewer import IntakeInterviewer
from app.judge.evaluator import HybridJudge
from app.llm.client import GeminiClient, LLMClientProtocol
from app.logging_config import logger
from app.models import (
    AgentProjectRecord,
    BaselineComparison,
    ChatMessage,
    ChatResponse,
    ClarifyingAnswer,
    ProjectStage,
    PromptTournamentResult,
    PromptVariantResult,
    RegressionTestReport,
    RequirementsDocument,
    UsageMetrics,
)
from app.optimizer.loop import CriticOptimizer, evaluate_agent_once
from app.reporting.reporter import (
    build_final_report,
    build_regression_report,
)
from app.retrieval.embeddings import EmbedderProtocol, get_embedder
from app.retrieval.vector_store import FaissVectorStore
from app.storage.db import ProjectStore


class FactoryService:
    """High-level service managing ForgeAI projects, pipelines, chat, and regression checks."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        store: Optional[ProjectStore] = None,
        llm: Optional[LLMClientProtocol] = None,
        embedder: Optional[EmbedderProtocol] = None,
    ):
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.store = store or ProjectStore(self.settings.db_path)
        self.llm: LLMClientProtocol = llm or GeminiClient(self.settings)
        self._embedder = embedder

    @property
    def embedder(self) -> EmbedderProtocol:
        if self._embedder is None:
            self._embedder = get_embedder(self.settings.embedding_model)
        return self._embedder

    def project_uploads_dir(self, project_id: str) -> Path:
        return self.settings.uploads_dir / project_id

    def project_processed_dir(self, project_id: str) -> Path:
        return self.settings.processed_dir / project_id

    def create_project(self, name: str, brief: str, is_demo: bool = False) -> AgentProjectRecord:
        pid = f"prj_{uuid4().hex[:10]}"
        project = AgentProjectRecord(
            project_id=pid,
            name=name.strip() or "Untitled Agent",
            brief=brief.strip(),
            is_demo=is_demo,
            current_step_message="Project created. Ready for document uploads.",
        )
        return self.store.save(project)

    def upload_file(self, project_id: str, filename: str, content_bytes: bytes) -> AgentProjectRecord:
        project = self._require_project(project_id)
        if len(project.documents) >= self.settings.max_files_per_agent:
            raise ValueError(f"Maximum {self.settings.max_files_per_agent} files per project.")
        save_uploaded_bytes(
            self.project_uploads_dir(project_id), filename, content_bytes, self.settings
        )
        return self._refresh_documents(project)

    def remove_file(self, project_id: str, filename: str) -> AgentProjectRecord:
        project = self._require_project(project_id)
        safe = sanitize_filename(filename)
        target = self.project_uploads_dir(project_id) / safe
        if target.exists():
            target.unlink()
        return self._refresh_documents(project)

    def _refresh_documents(self, project: AgentProjectRecord) -> AgentProjectRecord:
        parsed = load_directory(self.project_uploads_dir(project.project_id), self.settings)
        project.documents = summarize_documents(parsed)
        project.stage = ProjectStage.DOCUMENTS_PROCESSED
        project.current_step_message = f"Processed {len(project.documents)} document(s)."
        return self.store.save(project)

    def run_intake_analysis(self, project_id: str) -> AgentProjectRecord:
        project = self._require_project(project_id)
        parsed = load_directory(self.project_uploads_dir(project_id), self.settings)
        if not parsed:
            raise ValueError("Please upload at least one valid document before running intake.")
        project.documents = summarize_documents(parsed)
        interviewer = IntakeInterviewer(self.llm, self.settings)
        analysis = interviewer.analyze_brief(
            brief=project.brief,
            doc_infos=project.documents,
            parsed_docs=parsed,
            usage_tracker=project.usage_metrics,
        )
        project.intake_analysis = analysis
        if analysis.needs_clarification and analysis.questions:
            project.stage = ProjectStage.INTAKE_NEEDS_ANSWERS
            project.current_step_message = (
                f"Intake identified {len(analysis.questions)} clarifying question(s)."
            )
            return self.store.save(project)

        # No questions needed -> immediately synthesize requirements & grounding check
        return self.submit_clarifications_and_build_requirements(project_id, answers=[])

    def submit_clarifications_and_build_requirements(
        self,
        project_id: str,
        answers: List[ClarifyingAnswer],
    ) -> AgentProjectRecord:
        project = self._require_project(project_id)
        parsed = load_directory(self.project_uploads_dir(project_id), self.settings)
        project.clarifying_answers = answers
        interviewer = IntakeInterviewer(self.llm, self.settings)
        questions = project.intake_analysis.questions if project.intake_analysis else []
        reqs = interviewer.build_requirements(
            agent_name=project.name,
            brief=project.brief,
            doc_infos=project.documents,
            parsed_docs=parsed,
            questions=questions,
            answers=answers,
            usage_tracker=project.usage_metrics,
        )
        project.requirements = reqs

        guard = GroundabilityGuard(self.llm, self.settings)
        grounding = guard.assess(
            requirements=reqs,
            doc_infos=project.documents,
            parsed_docs=parsed,
            usage_tracker=project.usage_metrics,
        )
        project.grounding_report = grounding
        project.stage = ProjectStage.REQUIREMENTS_READY
        project.current_step_message = (
            f"Requirements generated. Groundability: {grounding.readiness_level} "
            f"({grounding.evidence_coverage_score:.0%})."
        )
        return self.store.save(project)

    def approve_or_update_requirements(
        self,
        project_id: str,
        updated_requirements: RequirementsDocument,
    ) -> AgentProjectRecord:
        """Feature 3: Optional Human Checkpoint before agent generation."""
        project = self._require_project(project_id)
        updated_requirements.approved_by_human = True
        project.requirements = updated_requirements
        parsed = load_directory(self.project_uploads_dir(project_id), self.settings)
        guard = GroundabilityGuard(self.llm, self.settings)
        project.grounding_report = guard.assess(
            requirements=updated_requirements,
            doc_infos=project.documents,
            parsed_docs=parsed,
            usage_tracker=project.usage_metrics,
        )
        project.stage = ProjectStage.GROUNDING_CHECKED
        project.current_step_message = "Requirements approved at human checkpoint."
        return self.store.save(project)

    def run_build_eval_optimize(
        self,
        project_id: str,
        enable_prompt_tournament: bool = False,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> AgentProjectRecord:
        """Execute Agent Generation -> Indexing -> Eval Generation -> Initial Eval -> Optimizer (<=3) -> Report."""
        t_start = time.perf_counter()
        project = self._require_project(project_id)
        parsed = load_directory(self.project_uploads_dir(project_id), self.settings)
        if not parsed:
            raise ValueError("Cannot build agent without uploaded documents.")

        if project.requirements is None or project.grounding_report is None:
            project = self.submit_clarifications_and_build_requirements(project_id, project.clarifying_answers)

        assert project.requirements is not None
        assert project.grounding_report is not None

        if not project.grounding_report.is_groundable:
            project.stage = ProjectStage.GROUNDING_CHECKED
            project.current_step_message = (
                "Blocked by Groundability Guard: uploaded documents lack sufficient evidence for this brief."
            )
            return self.store.save(project)

        def _notify(msg: str) -> None:
            logger.info("[%s] %s", project_id, msg)
            project.current_step_message = msg
            if progress_cb:
                progress_cb(msg)

        # 1. Generate Agent Definition
        _notify("Generating declarative Agent Definition and selecting tools...")
        generator = AgentGenerator(self.llm, self.settings)
        agent_def = generator.generate(
            requirements=project.requirements,
            grounding=project.grounding_report,
            doc_infos=project.documents,
            uploads_dir=self.project_uploads_dir(project_id),
            version=project.version,
            usage_tracker=project.usage_metrics,
        )

        # 2. Chunk & Build FAISS Index
        _notify("Chunking documents and building FAISS vector index...")
        chunks = chunk_documents(parsed, agent_def.chunking)
        store = FaissVectorStore(embedder=self.embedder)
        store.build(chunks)
        store.save(self.project_processed_dir(project_id))
        project.indexed_documents = list(project.documents)

        # 3. Generate Evaluation Dataset (>= 20 cases)
        _notify("Generating >=20 grounded evaluation test cases...")
        eval_gen = EvaluationGenerator(self.llm, self.settings)
        dataset = eval_gen.generate(
            requirements=project.requirements,
            grounding=project.grounding_report,
            parsed_docs=parsed,
            target_count=22,
            usage_tracker=project.usage_metrics,
        )
        project.eval_dataset = dataset

        # 4. Optional Prompt Tournament (Feature 1)
        judge = HybridJudge(self.llm, self.settings)
        tournament_result: Optional[PromptTournamentResult] = None
        if enable_prompt_tournament:
            _notify("Running Prompt Tournament across candidate system prompts...")
            candidates = generator.generate_prompt_candidates(
                agent_def=agent_def,
                requirements=project.requirements,
                grounding=project.grounding_report,
                usage_tracker=project.usage_metrics,
            )
            variant_results: List[PromptVariantResult] = []
            # Evaluate on a stratified slice (up to 8 cases) to keep tournament fast & economical, then pick best
            sample_cases = dataset.cases[: min(8, len(dataset.cases))]
            from app.models import EvalDataset

            sample_ds = EvalDataset(dataset_id=f"{dataset.dataset_id}_tourney", cases=sample_cases)
            best_score = -1.0
            best_prompt = agent_def.system_prompt
            best_name = ""
            for cand in candidates:
                sc = evaluate_agent_once(
                    project_id=project_id,
                    agent_def=agent_def,
                    dataset=sample_ds,
                    vector_store=store,
                    uploads_dir=self.project_uploads_dir(project_id),
                    llm=self.llm,
                    judge=judge,
                    iteration=0,
                    settings=self.settings,
                    usage_tracker=project.usage_metrics,
                    system_prompt_override=cand.system_prompt,
                )
                vr = PromptVariantResult(
                    variant_name=cand.variant_name,
                    strategy_focus=cand.strategy_focus,
                    system_prompt=cand.system_prompt,
                    overall_score=sc.overall_score,
                    groundedness_avg=sc.groundedness_avg,
                    hallucination_rate=sc.hallucination_rate,
                    appropriate_refusal_rate=sc.appropriate_refusal_rate,
                )
                variant_results.append(vr)
                if sc.overall_score > best_score:
                    best_score = sc.overall_score
                    best_prompt = cand.system_prompt
                    best_name = cand.variant_name

            for vr in variant_results:
                vr.selected = vr.variant_name == best_name
            agent_def.system_prompt = best_prompt
            tournament_result = PromptTournamentResult(
                variants=variant_results,
                winner_name=best_name,
                winner_score=best_score,
                notes=f"Evaluated {len(variant_results)} candidate prompts on {len(sample_cases)} stratified cases.",
            )
            project.prompt_tournament = tournament_result

        # 5. Initial Evaluation (Iteration 0)
        _notify(f"Running baseline evaluation on {len(dataset.cases)} test cases...")
        initial_scorecard = evaluate_agent_once(
            project_id=project_id,
            agent_def=agent_def,
            dataset=dataset,
            vector_store=store,
            uploads_dir=self.project_uploads_dir(project_id),
            llm=self.llm,
            judge=judge,
            iteration=0,
            settings=self.settings,
            usage_tracker=project.usage_metrics,
        )

        # 6. Critic & Optimizer Loop (max 3 iterations)
        _notify("Running Critic & Optimizer loop (max 3 iterations)...")
        optimizer = CriticOptimizer(self.llm, self.settings)
        final_agent, final_store, scorecards, logs = optimizer.optimize(
            project_id=project_id,
            initial_agent=agent_def,
            initial_scorecard=initial_scorecard,
            dataset=dataset,
            parsed_docs=parsed,
            vector_store=store,
            processed_dir=self.project_processed_dir(project_id),
            uploads_dir=self.project_uploads_dir(project_id),
            embedder=self.embedder,
            judge=judge,
            usage_tracker=project.usage_metrics,
            progress_cb=_notify,
        )
        final_store.save(self.project_processed_dir(project_id))

        project.usage_metrics.total_execution_ms = round(
            (time.perf_counter() - t_start) * 1000.0, 2
        )

        # 7. Final Honest Report
        project.agent_definition = final_agent
        project.scorecards = scorecards
        project.iteration_logs = logs
        project.final_report = build_final_report(
            project_id=project_id,
            requirements=project.requirements,
            grounding=project.grounding_report,
            agent_def=final_agent,
            dataset=dataset,
            scorecards=scorecards,
            iteration_logs=logs,
            usage_metrics=project.usage_metrics,
            prompt_tournament=tournament_result,
            baseline_comparison=project.baseline_comparison,
        )
        project.stage = ProjectStage.COMPLETED
        project.current_step_message = (
            f"Completed! Initial={project.final_report.initial_score:.1%}, "
            f"Final={project.final_report.final_score:.1%}."
        )
        return self.store.save(project, record_version=True)

    def run_baseline_comparison(
        self,
        project_id: str,
        baseline_name: str,
        baseline_system_prompt: str,
    ) -> BaselineComparison:
        """Feature 4: Compare manually written baseline prompt against factory agent on same eval dataset."""
        project = self._require_project(project_id)
        if not project.agent_definition or not project.eval_dataset or not project.final_report:
            raise ValueError("Project must complete agent generation and evaluation first.")
        store = FaissVectorStore.load(self.project_processed_dir(project_id), embedder=self.embedder)
        judge = HybridJudge(self.llm, self.settings)
        baseline_agent = project.agent_definition.model_copy(deep=True)
        baseline_agent.system_prompt = baseline_system_prompt
        # Baseline uses generic single-prompt without factory-tuned retrieval
        baseline_agent.retrieval.top_k = 3
        baseline_agent.retrieval.hybrid_keyword_boost = 0.0

        base_card = evaluate_agent_once(
            project_id=project_id,
            agent_def=baseline_agent,
            dataset=project.eval_dataset,
            vector_store=store,
            uploads_dir=self.project_uploads_dir(project_id),
            llm=self.llm,
            judge=judge,
            iteration=0,
            settings=self.settings,
            usage_tracker=project.usage_metrics,
        )
        factory_card = project.final_report.per_iteration_scorecards[-1]
        f_scores = {j.case_id: j.overall_score for j in factory_card.judge_results}
        b_scores = {j.case_id: j.overall_score for j in base_card.judge_results}

        better = [cid for cid, fs in f_scores.items() if fs - b_scores.get(cid, 0.0) >= 0.05]
        worse = [cid for cid, fs in f_scores.items() if b_scores.get(cid, 0.0) - fs >= 0.05]
        diff = round(project.final_report.final_score - base_card.overall_score, 4)

        summary = (
            f"Factory scored {project.final_report.final_score:.1%} vs manual baseline "
            f"{base_card.overall_score:.1%} ({diff:+.1%}). "
            f"Factory outperformed on {len(better)} case(s) and underperformed on {len(worse)} case(s)."
        )
        comparison = BaselineComparison(
            baseline_name=baseline_name,
            baseline_system_prompt=baseline_system_prompt,
            baseline_scorecard=base_card,
            factory_overall_score=project.final_report.final_score,
            baseline_overall_score=base_card.overall_score,
            score_difference=diff,
            factory_better_cases=better,
            factory_worse_cases=worse,
            summary=summary,
        )
        project.baseline_comparison = comparison
        project.final_report.baseline_comparison = comparison
        self.store.save(project)
        return comparison

    def run_regression_test(self, project_id: str) -> RegressionTestReport:
        """Feature 5: Detect document changes, rebuild FAISS index, and re-run prior eval dataset."""
        project = self._require_project(project_id)
        if not project.agent_definition or not project.eval_dataset or not project.scorecards:
            raise ValueError("Project needs an existing agent and baseline scorecard for regression testing.")

        # Compare against the corpus used by the active agent, not the latest
        # upload list: uploading a changed file refreshes `documents` first.
        baseline_docs = project.indexed_documents or project.documents
        old_hashes = {d.filename: d.sha256 for d in baseline_docs}
        parsed = load_directory(self.project_uploads_dir(project_id), self.settings)
        new_infos = summarize_documents(parsed)
        new_hashes = {d.filename: d.sha256 for d in new_infos}

        changed = [f for f, h in new_hashes.items() if f in old_hashes and old_hashes[f] != h]
        added = [f for f in new_hashes if f not in old_hashes]
        removed = [f for f in old_hashes if f not in new_hashes]

        chunks = chunk_documents(parsed, project.agent_definition.chunking)
        store = FaissVectorStore(embedder=self.embedder)
        store.build(chunks)
        store.save(self.project_processed_dir(project_id))

        judge = HybridJudge(self.llm, self.settings)
        prev_card = project.scorecards[-1]
        new_card = evaluate_agent_once(
            project_id=project_id,
            agent_def=project.agent_definition,
            dataset=project.eval_dataset,
            vector_store=store,
            uploads_dir=self.project_uploads_dir(project_id),
            llm=self.llm,
            judge=judge,
            iteration=prev_card.iteration + 1,
            settings=self.settings,
            usage_tracker=project.usage_metrics,
        )
        report = build_regression_report(
            changed_files=changed,
            added_files=added,
            removed_files=removed,
            previous_scorecard=prev_card,
            new_scorecard=new_card,
        )
        project.documents = new_infos
        project.indexed_documents = list(new_infos)
        project.version += 1
        project.agent_definition.version = project.version
        project.regression_reports.append(report)
        self.store.save(project, record_version=True)
        return report

    def chat(self, project_id: str, message: str) -> ChatResponse:
        project = self._require_project(project_id)
        if not project.agent_definition:
            raise ValueError("Agent has not been generated yet for this project.")
        store = FaissVectorStore.load(self.project_processed_dir(project_id), embedder=self.embedder)
        runner = AgentChatRunner(
            agent_def=project.agent_definition,
            vector_store=store,
            uploads_dir=self.project_uploads_dir(project_id),
            llm=self.llm,
            settings=self.settings,
        )
        hist = [{"role": m.role, "content": m.content} for m in project.chat_history]
        resp = runner.answer(
            project_id=project_id,
            user_query=message,
            history=hist,
            usage_tracker=project.usage_metrics,
        )
        project.chat_history.append(ChatMessage(role="user", content=message))
        project.chat_history.append(
            ChatMessage(
                role="assistant",
                content=resp.answer,
                citations=resp.citations,
                retrieved_chunks=resp.retrieved_chunks,
                tool_calls=resp.tool_calls,
                refused=resp.refused,
            )
        )
        self.store.save(project)
        return resp

    def clear_chat(self, project_id: str) -> AgentProjectRecord:
        project = self._require_project(project_id)
        project.chat_history = []
        return self.store.save(project)

    def _require_project(self, project_id: str) -> AgentProjectRecord:
        project = self.store.get(project_id)
        if not project:
            raise KeyError(f"Project '{project_id}' not found.")
        return project

