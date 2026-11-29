"""Requirement 3: Declarative Agent Generator with automatic selective tool binding."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.llm.client import LLMClientProtocol
from app.models import (
    AgentDefinition,
    AgentModelConfig,
    ChunkingConfig,
    DocumentFileInfo,
    GroundingReport,
    OutputContract,
    RequirementsDocument,
    RetrievalConfig,
    ToolSelectionItem,
    UsageMetrics,
)
from app.tool_registry.registry import TOOL_CATALOG, ToolRegistry


class _PromptVariantDraft(BaseModel):
    variant_name: str
    strategy_focus: str
    system_prompt: str


class _PromptDraftBundle(BaseModel):
    variants: List[_PromptVariantDraft] = Field(min_length=2, max_length=3)


class _AgentBlueprintPayload(BaseModel):
    description: str
    system_prompt: str
    chunk_size: int = Field(default=700, ge=250, le=2000)
    chunk_overlap: int = Field(default=120, ge=0, le=400)
    top_k: int = Field(default=5, ge=2, le=12)
    similarity_threshold: float = Field(default=0.18, ge=0.0, le=0.7)
    hybrid_keyword_boost: float = Field(default=0.15, ge=0.0, le=0.4)
    selected_tools: List[ToolSelectionItem] = Field(default_factory=list)
    refusal_phrase: str
    max_response_words: int = Field(default=300, ge=80, le=800)
    temperature: float = Field(default=0.1, ge=0.0, le=0.5)


class AgentGenerator:
    """Synthesizes a complete declarative AgentDefinition from requirements and grounding."""

    def __init__(self, llm: LLMClientProtocol, settings: Optional[Settings] = None):
        self.llm = llm
        self.settings = settings or get_settings()

    def generate(
        self,
        requirements: RequirementsDocument,
        grounding: GroundingReport,
        doc_infos: List[DocumentFileInfo],
        uploads_dir: Path,
        version: int = 1,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> AgentDefinition:
        tools_catalog_text = "\n".join(f"- {k}: {v}" for k, v in TOOL_CATALOG.items())
        docs_meta = "\n".join(
            f"- {d.filename} ({d.file_type}, cols={d.columns})" for d in doc_infos
        )

        prompt = (
            "You are the ForgeAI Agent Architect. Generate an optimal declarative agent configuration.\n\n"
            "Rules:\n"
            "1. system_prompt must instruct the agent to answer ONLY from retrieved documents and attached tools, "
            "cite exact filenames (and page/row when available), and refuse cleanly when evidence is missing.\n"
            "2. Explicitly incorporate unsupported_requirements and must_refuse_topics as refusal guardrails.\n"
            "3. For selected_tools, evaluate EACH tool in the catalog and set selected=true ONLY if genuinely needed.\n"
            "   Never attach all tools blindly. Provide clear rationale for each tool.\n"
            "4. Choose chunk_size/overlap suited to document structure (smaller ~550 for dense CSVs/tables, ~750 for narrative PDFs).\n\n"
            f"Requirements:\n{requirements.model_dump_json(indent=2)}\n\n"
            f"Grounding Report:\n{grounding.model_dump_json(indent=2)}\n\n"
            f"Documents:\n{docs_meta}\n\n"
            f"Tool Catalog:\n{tools_catalog_text}\n"
        )

        draft = self.llm.generate_structured(
            prompt=prompt,
            schema=_AgentBlueprintPayload,
            system_instruction="Produce a precise, production-ready agent configuration JSON.",
            model=self.settings.factory_model,
            temperature=0.1,
            usage_tracker=usage_tracker,
        )

        validated_tools = ToolRegistry.validate_tool_selection(
            draft.selected_tools, requirements, doc_infos
        )

        return AgentDefinition(
            agent_id=f"agt_{uuid4().hex[:10]}",
            agent_name=requirements.agent_name,
            version=version,
            description=draft.description,
            system_prompt=draft.system_prompt,
            chunking=ChunkingConfig(
                chunk_size=draft.chunk_size,
                chunk_overlap=min(draft.chunk_overlap, draft.chunk_size // 3),
                strategy="sentence_and_row_aware",
            ),
            retrieval=RetrievalConfig(
                embedding_model=self.settings.embedding_model,
                top_k=draft.top_k,
                similarity_threshold=draft.similarity_threshold,
                hybrid_keyword_boost=draft.hybrid_keyword_boost,
            ),
            selected_tools=validated_tools,
            output_contract=OutputContract(
                citation_required=True,
                refusal_phrase=draft.refusal_phrase,
                response_format="markdown_with_citations",
                max_response_words=draft.max_response_words,
                must_acknowledge_uncertainty=True,
            ),
            model_config_spec=AgentModelConfig(
                model_name=self.settings.agent_model,
                temperature=draft.temperature,
                max_output_tokens=1024,
            ),
        )

    def generate_prompt_candidates(
        self,
        agent_def: AgentDefinition,
        requirements: RequirementsDocument,
        grounding: GroundingReport,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> List[_PromptVariantDraft]:
        """Generate 2-3 competing system prompts for Prompt Tournament evaluation."""
        prompt = (
            "Generate 3 distinct candidate system prompts for an AI assistant to compete in a prompt tournament.\n"
            "1) 'Strict Evidence & Citation First' (strictly grounded, conservative refusal)\n"
            "2) 'Structured Analytical & Tool-Aware' (structured synthesis across sources + tools)\n"
            "3) 'Balanced Concise Specialist' (direct factual answers with explicit uncertainty boundaries)\n\n"
            f"Base Agent Description: {agent_def.description}\n"
            f"Must Answer: {requirements.must_answer_topics}\n"
            f"Must Refuse: {requirements.must_refuse_topics + grounding.unsupported_requirements}\n"
            f"Active Tools: {agent_def.active_tool_names()}\n"
            f"Refusal Phrase: {agent_def.output_contract.refusal_phrase}\n"
        )
        bundle = self.llm.generate_structured(
            prompt=prompt,
            schema=_PromptDraftBundle,
            system_instruction="Create 3 genuinely distinct system prompt strategies.",
            model=self.settings.factory_model,
            temperature=0.25,
            usage_tracker=usage_tracker,
        )
        return bundle.variants[:3]
