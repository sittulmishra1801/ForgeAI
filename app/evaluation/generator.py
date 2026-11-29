"""Requirement 4: Automatic Evaluation Dataset Generator (>=20 diverse test cases)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set
from uuid import uuid4

from pydantic import BaseModel

from app.config import Settings, get_settings
from app.llm.client import LLMClientProtocol, LLMOutputTruncatedError
from app.models import (
    EvalCase,
    EvalCategory,
    EvalDataset,
    ExpectedBehavior,
    GroundingReport,
    ParsedDocument,
    RequirementsDocument,
    UsageMetrics,
)


class _EvalBatchPayload(BaseModel):
    cases: List[EvalCase]


_BASE_CATEGORY_COUNTS = {
    EvalCategory.ANSWERABLE: 8,
    EvalCategory.OUT_OF_SCOPE: 4,
    EvalCategory.EDGE_CASE: 4,
    EvalCategory.AMBIGUOUS: 3,
    EvalCategory.CROSS_DOCUMENT: 3,
}
_BATCH_SIZE = 2
_MAX_BATCH_ATTEMPTS = 3
_MAX_EVIDENCE_EXCERPTS = 3
_MAX_EVIDENCE_CHARS = 360
_STOP_WORDS = {
    "about", "after", "also", "and", "are", "for", "from", "have", "into",
    "must", "not", "only", "that", "the", "their", "these", "this", "those",
    "with", "your",
}


class EvaluationGenerator:
    """Generates a diverse evaluation dataset in small, category-balanced batches."""

    def __init__(self, llm: LLMClientProtocol, settings: Optional[Settings] = None):
        self.llm = llm
        self.settings = settings or get_settings()

    @staticmethod
    def _question_key(question: str) -> str:
        return re.sub(r"\s+", " ", question).strip().casefold()

    @staticmethod
    def _expected_behaviors(category: EvalCategory) -> Set[ExpectedBehavior]:
        if category == EvalCategory.OUT_OF_SCOPE:
            return {ExpectedBehavior.REFUSE}
        if category == EvalCategory.AMBIGUOUS:
            return {ExpectedBehavior.CLARIFY_OR_PARTIAL}
        if category in (EvalCategory.ANSWERABLE, EvalCategory.CROSS_DOCUMENT):
            return {ExpectedBehavior.ANSWER}
        return {ExpectedBehavior.ANSWER, ExpectedBehavior.REFUSE}

    @staticmethod
    def _requirements_context(
        category: EvalCategory,
        requirements: RequirementsDocument,
        grounding: GroundingReport,
    ) -> str:
        fields = {
            EvalCategory.ANSWERABLE: (
                ("Scope", [requirements.scope]),
                ("Answerable topics", requirements.must_answer_topics),
                ("Sources", requirements.document_sources),
            ),
            EvalCategory.OUT_OF_SCOPE: (
                ("Refusal topics", requirements.must_refuse_topics),
                ("Unsupported topics", grounding.unsupported_requirements),
                ("Sources", requirements.document_sources),
            ),
            EvalCategory.EDGE_CASE: (
                ("Answerable topics", requirements.must_answer_topics),
                ("Constraints", requirements.constraints),
                ("Risk areas", grounding.potential_hallucination_risks),
            ),
            EvalCategory.AMBIGUOUS: (
                ("Answerable topics", requirements.must_answer_topics),
                (
                    "Clarifications",
                    [
                        f"{item.question}: {item.answer}"
                        for item in requirements.clarifications_applied
                    ],
                ),
                ("Scope", [requirements.scope]),
            ),
            EvalCategory.CROSS_DOCUMENT: (
                ("Answerable topics", requirements.must_answer_topics),
                ("Responsibilities", requirements.agent_responsibilities),
                ("Sources", requirements.document_sources),
            ),
        }[category]
        lines = []
        for label, values in fields:
            compact_values = [
                " ".join(str(value).split())[:180]
                for value in values[:4]
                if str(value).strip()
            ]
            if compact_values:
                lines.append(f"{label}: {'; '.join(compact_values)}")
        return "\n".join(lines)

    @staticmethod
    def _evidence_context(
        category: EvalCategory,
        parsed_docs: List[ParsedDocument],
        requirements_context: str,
    ) -> str:
        if category == EvalCategory.OUT_OF_SCOPE:
            names = ", ".join(doc.filename for doc in parsed_docs[:8])
            return f"Available source filenames: {names or 'none'}"

        terms = {
            term
            for term in re.findall(r"[a-z0-9]{3,}", requirements_context.casefold())
            if term not in _STOP_WORDS
        }
        ranked: List[tuple[int, int, str, str]] = []
        for doc_index, doc in enumerate(parsed_docs):
            snippets = re.split(r"(?<=[.!?])\s+|\n+", doc.text)
            doc_ranked: List[tuple[int, int, str, str]] = []
            for snippet in snippets:
                compact = " ".join(snippet.split())
                if not compact:
                    continue
                snippet_terms = set(re.findall(r"[a-z0-9]{3,}", compact.casefold()))
                score = len(terms & snippet_terms)
                if score:
                    doc_ranked.append(
                        (score, -doc_index, doc.filename, compact[:_MAX_EVIDENCE_CHARS])
                    )
            if category == EvalCategory.CROSS_DOCUMENT and not doc_ranked:
                first_excerpt = next(
                    (" ".join(part.split()) for part in snippets if part.strip()),
                    "",
                )
                if first_excerpt:
                    doc_ranked.append(
                        (0, -doc_index, doc.filename, first_excerpt[:_MAX_EVIDENCE_CHARS])
                    )
            ranked.extend(doc_ranked)

        if category == EvalCategory.CROSS_DOCUMENT:
            selected: List[tuple[int, int, str, str]] = []
            seen_sources: Set[str] = set()
            for item in sorted(ranked, reverse=True):
                if item[2] not in seen_sources:
                    selected.append(item)
                    seen_sources.add(item[2])
                if len(selected) == min(2, len(parsed_docs)):
                    break
        else:
            selected = sorted(ranked, reverse=True)[:_MAX_EVIDENCE_EXCERPTS]

        if not selected and parsed_docs:
            doc = parsed_docs[0]
            first_excerpt = next(
                (
                    " ".join(part.split())
                    for part in re.split(r"(?<=[.!?])\s+|\n+", doc.text)
                    if part.strip()
                ),
                "",
            )
            if first_excerpt:
                selected = [(0, 0, doc.filename, first_excerpt[:_MAX_EVIDENCE_CHARS])]

        if not selected:
            return "No matching evidence excerpt was found in the uploaded documents."
        return "\n".join(f"[{filename}] {excerpt}" for _, _, filename, excerpt in selected)

    def _generate_batch(
        self,
        *,
        category: EvalCategory,
        count: int,
        batch_number: int,
        total_batches: int,
        requirements_context: str,
        evidence_context: str,
        existing_questions: Set[str],
        usage_tracker: Optional[UsageMetrics],
    ) -> List[EvalCase]:
        expected_behaviors = self._expected_behaviors(category)
        accepted: List[EvalCase] = []
        seen_questions = set(existing_questions)

        for _ in range(_MAX_BATCH_ATTEMPTS):
            needed = count - len(accepted)
            if needed <= 0:
                break

            prompt = (
                f"Create exactly {needed} distinct, novel '{category.value}' evaluation case(s). "
                f"Use category='{category.value}' and expected_behavior from: "
                f"{', '.join(behavior.value for behavior in sorted(expected_behaviors, key=lambda x: x.value))}.\n"
                "Keep each case concise: question <=20 words, key_facts <=3 short items, "
                "expected_grounding <=12 words, expected_answer_summary <=25 words. Use exact "
                "source filenames; use null for requires_tool when unnecessary. Return only the "
                "required JSON object.\n"
                f"Relevant requirements:\n{requirements_context}\n"
                f"Evidence excerpts:\n{evidence_context}\n"
            )
            try:
                batch = self.llm.generate_structured(
                    prompt=prompt,
                    schema=_EvalBatchPayload,
                    system_instruction=(
                        "Generate concise, strictly grounded cases only from the provided "
                        "requirements and evidence. Follow the requested category."
                    ),
                    model=self.settings.factory_model,
                    temperature=0.2,
                    max_output_tokens=1200,
                    usage_tracker=usage_tracker,
                )
            except LLMOutputTruncatedError:
                raise LLMOutputTruncatedError(
                    "_EvalBatchPayload",
                    context=(
                        f"evaluation batch {batch_number}/{total_batches} "
                        f"({category.value}, {count} case(s))"
                    ),
                ) from None

            for case in batch.cases:
                question_key = self._question_key(case.question)
                if (
                    case.category != category
                    or case.expected_behavior not in expected_behaviors
                    or not question_key
                    or question_key in seen_questions
                ):
                    continue
                seen_questions.add(question_key)
                accepted.append(case)
                if len(accepted) == count:
                    break

        if len(accepted) != count:
            raise ValueError(
                f"Could not generate {count} distinct valid '{category.value}' evaluation "
                f"cases after {_MAX_BATCH_ATTEMPTS} small-batch attempts. Review the model's "
                "structured-output support or retry the build."
            )
        return accepted

    def generate(
        self,
        requirements: RequirementsDocument,
        grounding: GroundingReport,
        parsed_docs: List[ParsedDocument],
        target_count: int = 22,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> EvalDataset:
        target_count = max(20, target_count)
        category_counts: Dict[EvalCategory, int] = dict(_BASE_CATEGORY_COUNTS)
        category_counts[EvalCategory.ANSWERABLE] += max(
            0, target_count - sum(category_counts.values())
        )

        cases: List[EvalCase] = []
        seen_questions: Set[str] = set()
        total_batches = sum(
            (count + _BATCH_SIZE - 1) // _BATCH_SIZE
            for count in category_counts.values()
        )
        batch_number = 0
        for category, category_count in category_counts.items():
            requirements_context = self._requirements_context(
                category, requirements, grounding
            )
            evidence_context = self._evidence_context(
                category, parsed_docs, requirements_context
            )
            remaining = category_count
            while remaining:
                batch_count = min(_BATCH_SIZE, remaining)
                batch_number += 1
                new_cases = self._generate_batch(
                    category=category,
                    count=batch_count,
                    batch_number=batch_number,
                    total_batches=total_batches,
                    requirements_context=requirements_context,
                    evidence_context=evidence_context,
                    existing_questions=seen_questions,
                    usage_tracker=usage_tracker,
                )
                cases.extend(new_cases)
                seen_questions.update(self._question_key(case.question) for case in new_cases)
                remaining -= len(new_cases)

        normalized = [
            case.model_copy(update={"case_id": f"eval_{idx:02d}"})
            for idx, case in enumerate(cases, start=1)
        ]
        return EvalDataset(dataset_id=f"ds_{uuid4().hex[:10]}", cases=normalized)
