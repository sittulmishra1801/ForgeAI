"""Tool registry metadata, automatic selection heuristics, and callable binding."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List

from app.config import Settings, get_settings
from app.models import DocumentFileInfo, RequirementsDocument, ToolSelectionItem
from app.tool_registry.tools import (
    build_csv_lookup_tool,
    build_public_http_api_tool,
    calculator,
    current_date,
)

TOOL_CATALOG: Dict[str, str] = {
    "csv_lookup": "Structured lookup and filtering across uploaded CSV tables (catalogues, SKUs, pricing, records).",
    "calculator": "Safe exact arithmetic calculations (totals, leave days, discounts, unit conversions, lead times).",
    "current_date": "Returns the current calendar date/time for policy effective-date or deadline checks.",
    "public_http_api": "Read-only query against a configured safe public HTTP API (e.g., currency exchange rates).",
}


class ToolRegistry:
    """Manages available tools and binds only the tools selected for an AgentDefinition."""

    def __init__(self, uploads_dir: Path, settings: Settings | None = None):
        self.uploads_dir = uploads_dir
        self.settings = settings or get_settings()

    def available_tools(self) -> Dict[str, str]:
        return dict(TOOL_CATALOG)

    def get_callable_map(self) -> Dict[str, Callable[..., Any]]:
        return {
            "csv_lookup": build_csv_lookup_tool(self.uploads_dir),
            "calculator": calculator,
            "current_date": current_date,
            "public_http_api": build_public_http_api_tool(self.settings),
        }

    def bind_selected_tools(self, selected_names: List[str]) -> Dict[str, Callable[..., Any]]:
        all_tools = self.get_callable_map()
        return {name: all_tools[name] for name in selected_names if name in all_tools}

    @staticmethod
    def validate_tool_selection(
        proposed: List[ToolSelectionItem],
        requirements: RequirementsDocument,
        docs: List[DocumentFileInfo],
    ) -> List[ToolSelectionItem]:
        """Ensure every catalog tool has an entry and prevent spurious attachment."""
        has_csv = any(d.file_type == "csv" for d in docs)
        text_corpus = " ".join(
            [
                requirements.brief,
                requirements.scope,
                " ".join(requirements.tool_requirements),
                " ".join(requirements.must_answer_topics),
            ]
        ).lower()

        by_name = {item.tool_name: item for item in proposed if item.tool_name in TOOL_CATALOG}
        final: List[ToolSelectionItem] = []

        for tool_name, desc in TOOL_CATALOG.items():
            item = by_name.get(tool_name)
            if tool_name == "csv_lookup":
                if not has_csv:
                    final.append(
                        ToolSelectionItem(
                            tool_name=tool_name,
                            selected=False,
                            rationale="Not selected because no CSV documents were provided.",
                        )
                    )
                    continue
                if item is None:
                    final.append(
                        ToolSelectionItem(
                            tool_name=tool_name,
                            selected=True,
                            rationale="Selected because CSV data files are present and require exact row/column lookup.",
                        )
                    )
                    continue
            elif tool_name == "public_http_api":
                needs_http = any(
                    kw in text_corpus
                    for kw in ("currency", "exchange rate", "fx", "usd", "eur", "inr", "live api", "http api")
                )
                if item is None or (item.selected and not needs_http):
                    final.append(
                        ToolSelectionItem(
                            tool_name=tool_name,
                            selected=needs_http,
                            rationale=(
                                "Selected for live external reference lookups requested in requirements."
                                if needs_http
                                else "Not selected because requirements do not call for external live HTTP lookups."
                            ),
                        )
                    )
                    continue

            if item is not None:
                final.append(item)
            else:
                final.append(
                    ToolSelectionItem(
                        tool_name=tool_name,
                        selected=False,
                        rationale=f"Not required by agent scope ({desc})",
                    )
                )

        return final

