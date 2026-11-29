"""Requirement 1: Intake Interviewer module."""

from __future__ import annotations

from typing import List, Optional

from app.config import Settings, get_settings
from app.llm.client import LLMClientProtocol
from app.models import (
    ClarifyingAnswer,
    ClarifyingQuestion,
    DocumentFileInfo,
    IntakeAnalysis,
    ParsedDocument,
    RequirementsDocument,
    UsageMetrics,
)
from app.tool_registry.registry import TOOL_CATALOG


def _format_doc_context(doc_infos: List[DocumentFileInfo], parsed_docs: List[ParsedDocument]) -> str:
    by_name = {d.filename: d for d in parsed_docs}
    blocks = []
    for info in doc_infos:
        p = by_name.get(info.filename)
        excerpt = (p.text[:1400] if p else info.preview).strip()
        blocks.append(
            f"### File: {info.filename} (type={info.file_type}, chars={info.char_count}, "
            f"pages={info.page_count}, rows={info.row_count}, columns={info.columns})\n{excerpt}"
        )
    return "\n\n".join(blocks) if blocks else "No documents uploaded."


class IntakeInterviewer:
    """Analyzes user brief + uploaded documents and produces structured requirements."""

    def __init__(self, llm: LLMClientProtocol, settings: Optional[Settings] = None):
        self.llm = llm
        self.settings = settings or get_settings()

    def analyze_brief(
        self,
        brief: str,
        doc_infos: List[DocumentFileInfo],
        parsed_docs: List[ParsedDocument],
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> IntakeAnalysis:
        """Inspect brief and documents; ask at most 5 clarifying questions only when needed."""
        doc_context = _format_doc_context(doc_infos, parsed_docs)
        prompt = (
            "You are the ForgeAI Intake Interviewer. Analyze the user's one-paragraph brief and the "
            "uploaded document summaries below.\n\n"
            "Rules:\n"
            "- Only ask clarifying questions if genuinely missing info is needed (target audience, "
            "tone, refusal boundaries, edge-case behavior, or ambiguous scope).\n"
            "- If the brief and documents are already clear, set needs_clarification=false and questions=[].\n"
            "- Never generate more than 5 clarifying questions.\n"
            "- Each question must have a short question_id (q1, q2, ...), question, reason, and 2-3 suggested_options.\n\n"
            f"User Brief:\n{brief}\n\n"
            f"Uploaded Documents:\n{doc_context}\n"
        )
        analysis = self.llm.generate_structured(
            prompt=prompt,
            schema=IntakeAnalysis,
            system_instruction="You produce concise, high-signal intake analyses as strict JSON.",
            model=self.settings.factory_model,
            temperature=0.1,
            usage_tracker=usage_tracker,
        )
        # Hard enforcement of <= 5 questions
        analysis.questions = analysis.questions[:5]
        if not analysis.questions:
            analysis.needs_clarification = False
        return analysis

    def build_requirements(
        self,
        agent_name: str,
        brief: str,
        doc_infos: List[DocumentFileInfo],
        parsed_docs: List[ParsedDocument],
        questions: Optional[List[ClarifyingQuestion]] = None,
        answers: Optional[List[ClarifyingAnswer]] = None,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> RequirementsDocument:
        """Synthesize a complete RequirementsDocument incorporating brief, docs, and answers."""
        doc_context = _format_doc_context(doc_infos, parsed_docs)
        q_map = {q.question_id: q.question for q in (questions or [])}
        qa_pairs = []
        for ans in answers or []:
            if ans.answer.strip():
                qa_pairs.append({"question": q_map.get(ans.question_id, ans.question_id), "answer": ans.answer.strip()})

        qa_text = (
            "\n".join(f"- Q: {item['question']}\n  A: {item['answer']}" for item in qa_pairs)
            if qa_pairs
            else "No additional clarifications provided."
        )
        tools_desc = "\n".join(f"- {k}: {v}" for k, v in TOOL_CATALOG.items())

        prompt = (
            "You are the ForgeAI Requirements Architect. Produce a structured RequirementsDocument JSON.\n\n"
            "Ensure:\n"
            "- scope clearly bounds what the agent handles.\n"
            "- target_audience describes intended end users.\n"
            "- must_answer_topics are derived strictly from topics evidenced in the documents and brief.\n"
            "- must_refuse_topics include out-of-domain topics, speculative advice, and unsupported claims.\n"
            "- document_sources lists exact filenames of the uploaded documents.\n"
            "- tool_requirements lists only tool names from the tool catalog if genuinely needed.\n\n"
            f"Agent Name: {agent_name}\n"
            f"User Brief:\n{brief}\n\n"
            f"Clarifying Q&A:\n{qa_text}\n\n"
            f"Available Tools:\n{tools_desc}\n\n"
            f"Document Summaries:\n{doc_context}\n"
        )
        req = self.llm.generate_structured(
            prompt=prompt,
            schema=RequirementsDocument,
            system_instruction="Synthesize exact, grounded agent requirements as strict JSON.",
            model=self.settings.factory_model,
            temperature=0.1,
            usage_tracker=usage_tracker,
        )
        req.agent_name = req.agent_name or agent_name
        req.brief = brief
        req.document_sources = [d.filename for d in doc_infos]
        req.clarifications_applied = qa_pairs
        return req
