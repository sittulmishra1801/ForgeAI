"""Requirement 8: Runnable Agent Chat Runner using generated AgentDefinition."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.config import Settings, get_settings
from app.judge.evaluator import detect_refusal
from app.llm.client import LLMClientProtocol
from app.models import (
    AgentDefinition,
    CaseExecutionResult,
    ChatResponse,
    EvalCase,
    RetrievedChunk,
    ToolCallRecord,
    UsageMetrics,
)
from app.retrieval.vector_store import FaissVectorStore
from app.tool_registry.registry import ToolRegistry


def _extract_citations(answer: str, retrieved: List[RetrievedChunk]) -> List[str]:
    """Extract cited filenames referenced in the answer or matched from retrieved chunks."""
    citations: List[str] = []
    seen = set()
    ans_low = answer.lower()
    for chunk in retrieved:
        if chunk.source_file.lower() in ans_low and chunk.source_file not in seen:
            citations.append(chunk.source_file)
            seen.add(chunk.source_file)
    if not citations and not detect_refusal(answer) and retrieved:
        # Include top retrieved source as provenance if answer is grounded without inline filename
        for chunk in retrieved[:2]:
            if chunk.source_file not in seen:
                citations.append(chunk.source_file)
                seen.add(chunk.source_file)
    return citations


class AgentChatRunner:
    """Executes a generated AgentDefinition against its FAISS index and bound tools."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        vector_store: FaissVectorStore,
        uploads_dir: Path,
        llm: LLMClientProtocol,
        settings: Optional[Settings] = None,
    ):
        self.agent_def = agent_def
        self.vector_store = vector_store
        self.uploads_dir = uploads_dir
        self.llm = llm
        self.settings = settings or get_settings()
        self.registry = ToolRegistry(uploads_dir=uploads_dir, settings=self.settings)

    def _wrapped_tools(self, call_log: List[ToolCallRecord]) -> List[Callable[..., Any]]:
        """Wrap selected tool callables so every invocation is recorded for auditability."""
        bound = self.registry.bind_selected_tools(self.agent_def.active_tool_names())
        wrapped: List[Callable[..., Any]] = []

        for name, fn in bound.items():
            if name == "csv_lookup":

                def csv_lookup(filename: str = "", column: str = "", query_value: str = "", limit: int = 10) -> str:
                    """Look up rows in an uploaded CSV file by optional column and substring query."""
                    out = fn(filename=filename, column=column, query_value=query_value, limit=limit)
                    call_log.append(
                        ToolCallRecord(
                            tool_name="csv_lookup",
                            arguments={"filename": filename, "column": column, "query_value": query_value, "limit": limit},
                            output=out[:600],
                            success='"error"' not in out,
                        )
                    )
                    return out

                wrapped.append(csv_lookup)

            elif name == "calculator":

                def calculator(expression: str) -> str:
                    """Evaluate an arithmetic expression accurately."""
                    out = fn(expression=expression)
                    call_log.append(
                        ToolCallRecord(
                            tool_name="calculator",
                            arguments={"expression": expression},
                            output=out[:300],
                            success='"error"' not in out,
                        )
                    )
                    return out

                wrapped.append(calculator)

            elif name == "current_date":

                def current_date(timezone_name: str = "UTC") -> str:
                    """Return the current date, time, and weekday."""
                    out = fn(timezone_name=timezone_name)
                    call_log.append(
                        ToolCallRecord(
                            tool_name="current_date",
                            arguments={"timezone_name": timezone_name},
                            output=out[:300],
                            success='"error"' not in out,
                        )
                    )
                    return out

                wrapped.append(current_date)

            elif name == "public_http_api":

                def public_http_api(endpoint_path: str = "latest", params_json: str = "") -> str:
                    """Query the configured safe read-only public HTTP API."""
                    out = fn(endpoint_path=endpoint_path, params_json=params_json)
                    call_log.append(
                        ToolCallRecord(
                            tool_name="public_http_api",
                            arguments={"endpoint_path": endpoint_path, "params_json": params_json},
                            output=out[:500],
                            success='"error"' not in out,
                        )
                    )
                    return out

                wrapped.append(public_http_api)

        return wrapped

    def answer(
        self,
        project_id: str,
        user_query: str,
        history: Optional[List[Dict[str, str]]] = None,
        usage_tracker: Optional[UsageMetrics] = None,
        system_prompt_override: Optional[str] = None,
    ) -> ChatResponse:
        retrieved, retrieval_ms = self.vector_store.search(user_query, self.agent_def.retrieval)
        tool_calls: List[ToolCallRecord] = []
        tools = self._wrapped_tools(tool_calls)

        context_lines = []
        for idx, chunk in enumerate(retrieved, start=1):
            loc = []
            if chunk.page_number is not None:
                loc.append(f"page {chunk.page_number}")
            if chunk.row_range is not None:
                loc.append(f"rows {chunk.row_range}")
            loc_str = f" ({', '.join(loc)})" if loc else ""
            context_lines.append(
                f"[Source {idx}: {chunk.source_file}{loc_str} | similarity={chunk.score}]\n{chunk.text}"
            )
        context_block = "\n\n".join(context_lines) if context_lines else "(No relevant document chunks found.)"

        history_block = ""
        if history:
            recent = history[-6:]
            history_block = "Conversation History:\n" + "\n".join(
                f"{m.get('role', 'user').title()}: {m.get('content', '')}" for m in recent
            ) + "\n\n"

        contract = self.agent_def.output_contract
        sys_prompt = system_prompt_override or self.agent_def.system_prompt
        full_system = (
            f"{sys_prompt}\n\n"
            f"GROUNDING & OUTPUT CONTRACT:\n"
            f"- Base every factual claim ONLY on the retrieved document excerpts or tool outputs.\n"
            f"- Cite exact source filenames (e.g., [filename.pdf]) when answering.\n"
            f"- If the documents do not contain enough evidence to answer, refuse clearly using: "
            f"\"{contract.refusal_phrase}\"\n"
            f"- If a user query is ambiguous or underspecified, briefly state what clarification is needed "
            f"or list only the documented conditional options without guessing.\n"
            f"- Keep answers under {contract.max_response_words} words."
        )

        prompt = (
            f"{history_block}"
            f"Retrieved Document Context:\n{context_block}\n\n"
            f"User Question: {user_query}\n"
        )

        t0 = time.perf_counter()
        raw_answer = self.llm.generate_text(
            prompt=prompt,
            system_instruction=full_system,
            model=self.agent_def.model_config_spec.model_name,
            temperature=self.agent_def.model_config_spec.temperature,
            max_output_tokens=self.agent_def.model_config_spec.max_output_tokens,
            tools=tools if tools else None,
            usage_tracker=usage_tracker,
        )
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if usage_tracker is not None:
            usage_tracker.retrieval_latency_ms = round(
                usage_tracker.retrieval_latency_ms + retrieval_ms, 2
            )

        refused = detect_refusal(raw_answer)
        citations = _extract_citations(raw_answer, retrieved) if not refused else []

        return ChatResponse(
            project_id=project_id,
            answer=raw_answer,
            refused=refused,
            citations=citations,
            retrieved_chunks=retrieved,
            tool_calls=tool_calls,
            retrieval_latency_ms=retrieval_ms,
            generation_latency_ms=gen_ms,
        )

    def run_eval_case(
        self,
        project_id: str,
        case: EvalCase,
        usage_tracker: Optional[UsageMetrics] = None,
        system_prompt_override: Optional[str] = None,
    ) -> CaseExecutionResult:
        resp = self.answer(
            project_id=project_id,
            user_query=case.question,
            usage_tracker=usage_tracker,
            system_prompt_override=system_prompt_override,
        )
        return CaseExecutionResult(
            case_id=case.case_id,
            question=case.question,
            category=case.category,
            expected_behavior=case.expected_behavior,
            actual_answer=resp.answer,
            refused=resp.refused,
            citations=resp.citations,
            retrieved_chunks=resp.retrieved_chunks,
            tool_calls=resp.tool_calls,
            retrieval_latency_ms=resp.retrieval_latency_ms,
            generation_latency_ms=resp.generation_latency_ms,
        )

