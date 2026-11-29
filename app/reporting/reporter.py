"""Requirement 7 & Advanced Reporting: Honest Reports, Markdown Export, Regression & Baseline Comparison."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.models import (
    AgentDefinition,
    AgentProjectRecord,
    BaselineComparison,
    EvalDataset,
    EvalScorecard,
    FinalReport,
    GroundingReport,
    IterationLog,
    PromptTournamentResult,
    RegressionTestReport,
    RequirementsDocument,
    UsageMetrics,
)


def build_final_report(
    project_id: str,
    requirements: RequirementsDocument,
    grounding: GroundingReport,
    agent_def: AgentDefinition,
    dataset: EvalDataset,
    scorecards: List[EvalScorecard],
    iteration_logs: List[IterationLog],
    usage_metrics: UsageMetrics,
    prompt_tournament: Optional[PromptTournamentResult] = None,
    baseline_comparison: Optional[BaselineComparison] = None,
) -> FinalReport:
    """Assemble an honest, unmanipulated FinalReport from actual scorecards."""
    initial = scorecards[0].overall_score if scorecards else 0.0
    # Best achieved or final active scorecard (honestly reflect final iteration score)
    best_or_final_card = scorecards[-1] if scorecards else None
    # If the final iteration reverted due to regression, use the scorecard of the deployed agent
    if (
        iteration_logs
        and iteration_logs[-1].stop_reason
        and "reverted" in iteration_logs[-1].stop_reason
        and len(scorecards) >= 2
    ):
        deployed_card = scorecards[-2]
    else:
        deployed_card = best_or_final_card

    final_score = deployed_card.overall_score if deployed_card else 0.0

    case_map = {c.case_id: c for c in dataset.cases}
    exec_map = {e.case_id: e for e in (deployed_card.case_results if deployed_card else [])}
    remaining_failures: List[Dict[str, Any]] = []
    if deployed_card:
        for j in deployed_card.judge_results:
            if not j.passed:
                c = case_map.get(j.case_id)
                e = exec_map.get(j.case_id)
                remaining_failures.append(
                    {
                        "case_id": j.case_id,
                        "category": c.category.value if c else "",
                        "question": c.question if c else "",
                        "expected_behavior": c.expected_behavior.value if c else "",
                        "actual_answer": e.actual_answer if e else "",
                        "failure_category": j.failure_category.value,
                        "overall_score": j.overall_score,
                        "reasoning": j.judge_reasoning,
                    }
                )

    history: List[str] = []
    if scorecards:
        history.append(
            f"Iteration 0 (Initial): score={scorecards[0].overall_score:.4f}, "
            f"passed={scorecards[0].passed_cases}/{scorecards[0].total_cases}"
        )
    for log in iteration_logs:
        fix_summary = "; ".join(f.change_summary for f in log.fixes_applied) or "No edits"
        history.append(
            f"Iteration {log.iteration}: {log.score_before:.4f} -> {log.score_after:.4f} "
            f"(delta={log.delta:+.4f}) | Fixes: {fix_summary} | Stop: {log.stop_reason or 'continue'}"
        )

    return FinalReport(
        project_id=project_id,
        agent_name=agent_def.agent_name,
        agent_definition=agent_def,
        requirements=requirements,
        grounding_report=grounding,
        initial_score=round(initial, 4),
        final_score=round(final_score, 4),
        per_iteration_scorecards=scorecards,
        iteration_logs=iteration_logs,
        remaining_failures=remaining_failures,
        improvement_history=history,
        prompt_tournament=prompt_tournament,
        baseline_comparison=baseline_comparison,
        usage_metrics=usage_metrics,
    )


def render_report_markdown(report: FinalReport) -> str:
    """Render a clean human-readable Markdown report for export and demo review."""
    lines = [
        f"# ForgeAI Final Evaluation Report — {report.agent_name}",
        "",
        f"- **Project ID:** `{report.project_id}`",
        f"- **Agent ID:** `{report.agent_definition.agent_id}` (v{report.agent_definition.version})",
        f"- **Initial Score:** `{report.initial_score:.2%}`",
        f"- **Final Score:** `{report.final_score:.2%}`",
        f"- **Net Improvement:** `{report.final_score - report.initial_score:+.2%}`",
        f"- **Remaining Failures:** `{len(report.remaining_failures)}`",
        "",
        "## 1. Groundability Assessment",
        f"- **Readiness:** `{report.grounding_report.readiness_level}` (coverage `{report.grounding_report.evidence_coverage_score:.2%}`)",
        f"- **Supported Requirements:** {', '.join(report.grounding_report.supported_requirements) or 'None'}",
        f"- **Unsupported Requirements:** {', '.join(report.grounding_report.unsupported_requirements) or 'None'}",
        f"- **Hallucination Risks:** {', '.join(report.grounding_report.potential_hallucination_risks) or 'None'}",
        "",
        "## 2. Agent Definition Summary",
        f"- **Model:** `{report.agent_definition.model_config_spec.model_name}` (temp={report.agent_definition.model_config_spec.temperature})",
        f"- **Embedding:** `{report.agent_definition.retrieval.embedding_model}`",
        f"- **Retrieval:** top_k={report.agent_definition.retrieval.top_k}, threshold={report.agent_definition.retrieval.similarity_threshold}, keyword_boost={report.agent_definition.retrieval.hybrid_keyword_boost}",
        f"- **Chunking:** size={report.agent_definition.chunking.chunk_size}, overlap={report.agent_definition.chunking.chunk_overlap}",
        f"- **Selected Tools:** {', '.join(report.agent_definition.active_tool_names()) or 'None'}",
        "",
        "### Tool Selection Rationale",
    ]
    for t in report.agent_definition.selected_tools:
        status = "SELECTED" if t.selected else "NOT SELECTED"
        lines.append(f"- `{t.tool_name}` ({status}): {t.rationale}")

    lines.extend(["", "## 3. Per-Iteration Scorecards"])
    lines.append("| Iteration | Passed | Overall | Groundedness | Correctness | Refusal Rate | Hallucination Rate |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for sc in report.per_iteration_scorecards:
        lines.append(
            f"| {sc.iteration} | {sc.passed_cases}/{sc.total_cases} | {sc.overall_score:.2%} | "
            f"{sc.groundedness_avg:.2%} | {sc.factual_correctness_avg:.2%} | "
            f"{sc.appropriate_refusal_rate:.2%} | {sc.hallucination_rate:.2%} |"
        )

    lines.extend(["", "## 4. Optimization History"])
    for item in report.improvement_history:
        lines.append(f"- {item}")

    if report.prompt_tournament:
        lines.extend(["", "## 5. Prompt Tournament"])
        lines.append(f"- **Winner:** `{report.prompt_tournament.winner_name}` ({report.prompt_tournament.winner_score:.2%})")
        for v in report.prompt_tournament.variants:
            lines.append(
                f"  - `{v.variant_name}` ({v.strategy_focus}): overall={v.overall_score:.2%}, "
                f"grounded={v.groundedness_avg:.2%}, hallucination={v.hallucination_rate:.2%}"
            )

    if report.baseline_comparison:
        bc = report.baseline_comparison
        lines.extend(["", "## 6. Factory vs. Human Baseline"])
        lines.append(f"- **Factory Score:** `{bc.factory_overall_score:.2%}` vs **Baseline ({bc.baseline_name}):** `{bc.baseline_overall_score:.2%}` (diff `{bc.score_difference:+.2%}`)")
        lines.append(f"- **Summary:** {bc.summary}")

    lines.extend(["", "## 7. Remaining Failures (Honest Audit)"])
    if not report.remaining_failures:
        lines.append("- None. All evaluation cases passed.")
    else:
        for fail in report.remaining_failures:
            lines.append(
                f"- **{fail['case_id']}** ({fail['category']} | `{fail['failure_category']}` | score `{fail['overall_score']:.2f}`): "
                f"{fail['question']} — *{fail['reasoning']}*"
            )

    m = report.usage_metrics
    lines.extend(
        [
            "",
            "## 8. Usage & Latency Telemetry",
            f"- **LLM Calls:** {m.total_llm_calls} | **Tokens:** {m.total_tokens} (in={m.prompt_tokens}, out={m.output_tokens})",
            f"- **API Latency:** {m.api_latency_ms:.1f} ms | **Retrieval Latency:** {m.retrieval_latency_ms:.1f} ms | **Total Execution:** {m.total_execution_ms:.1f} ms",
            f"- **Estimated Cost (USD):** ${m.estimated_cost_usd:.5f} (pricing_reliable={m.pricing_reliable})",
        ]
    )
    return "\n".join(lines)


def build_regression_report(
    changed_files: List[str],
    added_files: List[str],
    removed_files: List[str],
    previous_scorecard: EvalScorecard,
    new_scorecard: EvalScorecard,
) -> RegressionTestReport:
    prev_map = {j.case_id: j.passed for j in previous_scorecard.judge_results}
    new_map = {j.case_id: j.passed for j in new_scorecard.judge_results}
    newly_failing = [cid for cid, was_ok in prev_map.items() if was_ok and not new_map.get(cid, False)]
    newly_passing = [cid for cid, was_ok in prev_map.items() if not was_ok and new_map.get(cid, False)]
    return RegressionTestReport(
        changed_files=changed_files,
        added_files=added_files,
        removed_files=removed_files,
        previous_score=previous_scorecard.overall_score,
        new_score=new_scorecard.overall_score,
        newly_failing_case_ids=newly_failing,
        newly_passing_case_ids=newly_passing,
        new_scorecard=new_scorecard,
    )


def export_project_artifacts(project: AgentProjectRecord, export_dir) -> Dict[str, str]:
    """Save requirements, agent definition, eval dataset, iteration logs, scorecards, and final report."""
    export_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    if project.requirements:
        p = export_dir / "requirements.json"
        p.write_text(project.requirements.model_dump_json(indent=2), encoding="utf-8")
        written["requirements"] = str(p)

    if project.grounding_report:
        p = export_dir / "grounding_report.json"
        p.write_text(project.grounding_report.model_dump_json(indent=2), encoding="utf-8")
        written["grounding_report"] = str(p)

    if project.agent_definition:
        p = export_dir / "agent_definition.json"
        p.write_text(project.agent_definition.model_dump_json(indent=2), encoding="utf-8")
        written["agent_definition"] = str(p)

    if project.eval_dataset:
        p = export_dir / "evaluation_dataset.json"
        p.write_text(project.eval_dataset.model_dump_json(indent=2), encoding="utf-8")
        written["evaluation_dataset"] = str(p)

    if project.scorecards:
        import json

        p = export_dir / "scorecards.json"
        p.write_text(
            json.dumps([s.model_dump() for s in project.scorecards], indent=2),
            encoding="utf-8",
        )
        written["scorecards"] = str(p)

    if project.iteration_logs:
        import json

        p = export_dir / "iteration_logs.json"
        p.write_text(
            json.dumps([l.model_dump() for l in project.iteration_logs], indent=2),
            encoding="utf-8",
        )
        written["iteration_logs"] = str(p)

    if project.final_report:
        p_json = export_dir / "final_report.json"
        p_json.write_text(project.final_report.model_dump_json(indent=2), encoding="utf-8")
        written["final_report_json"] = str(p_json)

        p_md = export_dir / "final_report.md"
        p_md.write_text(render_report_markdown(project.final_report), encoding="utf-8")
        written["final_report_md"] = str(p_md)

    return written

