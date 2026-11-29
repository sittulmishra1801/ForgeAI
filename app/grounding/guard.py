"""Requirement 2: Groundability Guard checking document evidence sufficiency."""

from __future__ import annotations

from typing import List, Optional

from app.config import Settings, get_settings
from app.llm.client import LLMClientProtocol
from app.models import (
    DocumentFileInfo,
    GroundingReport,
    ParsedDocument,
    RequirementsDocument,
    UsageMetrics,
)


class GroundabilityGuard:
    """Verifies whether uploaded documents support requested agent requirements."""

    def __init__(self, llm: LLMClientProtocol, settings: Optional[Settings] = None):
        self.llm = llm
        self.settings = settings or get_settings()

    def assess(
        self,
        requirements: RequirementsDocument,
        doc_infos: List[DocumentFileInfo],
        parsed_docs: List[ParsedDocument],
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> GroundingReport:
        if not parsed_docs or sum(len(d.text.strip()) for d in parsed_docs) < 50:
            return GroundingReport(
                is_groundable=False,
                readiness_level="insufficient",
                evidence_coverage_score=0.0,
                supported_requirements=[],
                unsupported_requirements=list(requirements.must_answer_topics or [requirements.scope]),
                missing_information=["No readable document content was provided."],
                potential_hallucination_risks=[
                    "Without source documents, any domain answer would be fabricated."
                ],
                recommendations=[
                    "Upload relevant PDF, CSV, or TXT documents covering the requested scope."
                ],
            )

        evidence_snips = []
        for doc in parsed_docs:
            evidence_snips.append(f"=== {doc.filename} ({doc.file_type}) ===\n{doc.text[:3000]}")
        evidence_blob = "\n\n".join(evidence_snips)

        prompt = (
            "You are the ForgeAI Groundability Guard. Audit whether the uploaded documents provide "
            "sufficient factual evidence to build the requested AI agent WITHOUT fabricating missing facts.\n\n"
            "Instructions:\n"
            "- Compare every topic in must_answer_topics and agent_responsibilities against the document text.\n"
            "- Flag any requested capability or topic that lacks document support under unsupported_requirements and missing_information.\n"
            "- Identify specific hallucination risks if the agent were to extrapolate.\n"
            "- Set readiness_level to 'sufficient', 'partial', or 'insufficient'.\n"
            "- Set is_groundable=false ONLY if documents are irrelevant or severely insufficient (< 0.35 coverage).\n\n"
            f"Requirements:\n{requirements.model_dump_json(indent=2)}\n\n"
            f"Document Evidence:\n{evidence_blob}\n"
        )
        report = self.llm.generate_structured(
            prompt=prompt,
            schema=GroundingReport,
            system_instruction="Be strictly honest about gaps between requirements and document evidence.",
            model=self.settings.factory_model,
            temperature=0.05,
            usage_tracker=usage_tracker,
        )
        # Deterministic sanity check on coverage score vs readiness
        if report.evidence_coverage_score < 0.35:
            report.is_groundable = False
            report.readiness_level = "insufficient"
        elif report.unsupported_requirements and report.readiness_level == "sufficient":
            report.readiness_level = "partial"
        return report
