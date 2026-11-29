"""Execute both mandatory ForgeAI demonstrations through the same FactoryService."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.llm.client import GeminiClient, LLMUnavailableError
from app.reporting.reporter import export_project_artifacts
from app.services.factory_service import FactoryService
from demo_runs.prepare_demo_docs import prepare_demo_corpora


def run_single_demo(
    svc: FactoryService,
    name: str,
    brief: str,
    docs_dir: Path,
    export_dir: Path,
    run_baseline: bool = False,
    execution_mode: str = "live_gemini",
) -> None:
    print(f"\n=== Running ForgeAI Factory Demo: {name} ===")
    project = svc.create_project(name=name, brief=brief, is_demo=True)

    for doc_path in sorted(docs_dir.iterdir()):
        if doc_path.is_file():
            project = svc.upload_file(project.project_id, doc_path.name, doc_path.read_bytes())

    project = svc.run_intake_analysis(project.project_id)
    if project.intake_analysis and project.intake_analysis.questions:
        # Answer clarifying questions automatically using concise defaults for scripted demo
        from app.models import ClarifyingAnswer

        auto_answers = [
            ClarifyingAnswer(
                question_id=q.question_id,
                answer=(q.suggested_options[0] if q.suggested_options else "Strict document-grounded answers only."),
            )
            for q in project.intake_analysis.questions
        ]
        project = svc.submit_clarifications_and_build_requirements(project.project_id, auto_answers)

    finished = svc.run_build_eval_optimize(project.project_id, enable_prompt_tournament=True)
    if run_baseline and finished.final_report:
        svc.run_baseline_comparison(
            finished.project_id,
            baseline_name="Manual Single-Prompt HR Baseline",
            baseline_system_prompt=(
                "You are an HR helper. Answer employee questions about company policies concisely. "
                "If unsure, say you do not know."
            ),
        )
        finished = svc.store.get(finished.project_id) or finished

    written = export_project_artifacts(finished, export_dir / "artifacts")
    metadata = {
        "execution_mode": execution_mode,
        "score_interpretation": (
            "Mock-only plumbing check; scores do not measure live Gemini quality."
            if execution_mode == "offline_mock"
            else "Live Gemini run; scores are specific to this model, prompt, corpus, and evaluation set."
        ),
        "mock_fixture_caveat": (
            "The offline MockLLMClient includes HR-oriented canned test fixtures. In particular, the spare-parts mock artifacts verify pipeline execution only and must not be treated as procurement quality evaluation."
            if execution_mode == "offline_mock"
            else None
        ),
        "project_id": finished.project_id,
        "agent_name": finished.name,
        "artifacts": sorted(Path(path).name for path in written.values()),
    }
    (export_dir / "artifacts" / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(written) + 1} artifact files to {export_dir / 'artifacts'}")
    if finished.final_report:
        print(
            f"Score: initial={finished.final_report.initial_score:.2%} -> "
            f"final={finished.final_report.final_score:.2%} "
            f"(iterations={len(finished.iteration_logs)})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run both ForgeAI demonstrations.")
    parser.add_argument(
        "--dry-run-mock",
        action="store_true",
        help="Run using offline MockLLMClient ONLY for local verification without a provider API key.",
    )
    args = parser.parse_args()

    settings = get_settings()
    corpora = prepare_demo_corpora(settings.demo_runs_dir)

    if args.dry_run_mock:
        from app.retrieval.embeddings import DeterministicHashEmbedder
        from tests.conftest import MockLLMClient

        svc = FactoryService(
            settings=settings,
            llm=MockLLMClient(simulate_initial_defect=True),
            embedder=DeterministicHashEmbedder(),
        )
    else:
        if not settings.llm_api_configured:
            key_name = (
                "OPENROUTER_API_KEY and OPENROUTER_MODEL"
                if settings.llm_provider == "openrouter"
                else "GEMINI_API_KEY"
            )
            print(
                f"ERROR: {key_name} is not configured in .env. "
                "Set the selected provider configuration before executing live ForgeAI demo runs.",
                file=sys.stderr,
            )
            return 1
        svc = FactoryService(settings=settings, llm=GeminiClient(settings))

    try:
        run_single_demo(
            svc=svc,
            name="HR Policy Assistant",
            brief=(
                "Build an internal OceanAI HR Policy Assistant for full-time employees that answers "
                "questions about annual leave, sick leave, carryover limits, parental leave, health "
                "benefits, hybrid work rules, L&D stipends, and travel expenses strictly from the "
                "uploaded HR policy PDFs, citing sources and refusing salary band or personal legal questions."
            ),
            docs_dir=Path(corpora["hr_dir"]),
            export_dir=settings.demo_runs_dir / "demo_1_hr_policy",
            run_baseline=True,
            execution_mode="offline_mock" if args.dry_run_mock else "live_gemini",
        )

        run_single_demo(
            svc=svc,
            name="Spare Parts Procurement Assistant",
            brief=(
                "Build a Spare Parts Procurement Assistant for plant engineers and buyers that answers "
                "questions about spare part SKUs, technical specs, unit prices, stock quantities, reorder "
                "points, supplier payment terms, MOQs, discounts, shipping fees, and approval thresholds "
                "from the catalog CSV and supplier SLA PDF, using CSV lookup and calculator tools when "
                "needed and refusing competitor pricing or unapproved vendor quotes."
            ),
            docs_dir=Path(corpora["parts_dir"]),
            export_dir=settings.demo_runs_dir / "demo_2_spare_parts",
            run_baseline=False,
            execution_mode="offline_mock" if args.dry_run_mock else "live_gemini",
        )
    except LLMUnavailableError as exc:
        print(f"Gemini API error: {exc}", file=sys.stderr)
        return 1

    print("\nBoth ForgeAI demonstrations completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
