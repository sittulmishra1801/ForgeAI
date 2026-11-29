"""Safe built-in tools for ForgeAI generated agents."""

from __future__ import annotations

import ast
import json
import operator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from app.config import Settings, get_settings

# Safe AST operators for calculator tool
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "round": round,
    "min": min,
    "max": max,
    "abs": abs,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("Exponent too large.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_eval_ast(a) for a in node.args]
        return float(fn(*args))
    raise ValueError("Unsupported mathematical expression.")


def calculator(expression: str) -> str:
    """Safely evaluate a numeric arithmetic expression (e.g., '25 * 14.5 + 100')."""
    expr = expression.strip()
    if not expr or len(expr) > 200:
        return json.dumps({"error": "Expression must be between 1 and 200 characters."})
    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_ast(tree)
        if result.is_integer():
            formatted: Any = int(result)
        else:
            formatted = round(result, 6)
        return json.dumps({"expression": expr, "result": formatted})
    except Exception as exc:
        return json.dumps({"error": f"Invalid calculation: {exc}"})


def current_date(timezone_name: str = "UTC") -> str:
    """Return the current date, time, and weekday in the requested timezone."""
    try:
        tz = ZoneInfo(timezone_name)
    except Exception:
        tz = timezone.utc
        timezone_name = "UTC"
    now = datetime.now(tz)
    return json.dumps(
        {
            "timezone": timezone_name,
            "iso_datetime": now.isoformat(),
            "date": now.strftime("%Y-%m-%d"),
            "weekday": now.strftime("%A"),
        }
    )


def build_csv_lookup_tool(uploads_dir: Path) -> Callable[[str, str, str, int], str]:
    """Create a sandboxed CSV lookup tool scoped strictly to the project's uploaded CSVs."""

    def csv_lookup(filename: str, column: str = "", query_value: str = "", limit: int = 10) -> str:
        """Look up rows in an uploaded CSV file by optional column and substring match."""
        safe_name = Path(filename).name
        available = {p.name: p for p in uploads_dir.glob("*.csv")} if uploads_dir.exists() else {}
        if not available:
            return json.dumps({"error": "No CSV files are available for this agent."})
        target = available.get(safe_name)
        if target is None and len(available) == 1 and not safe_name:
            target = next(iter(available.values()))
        if target is None:
            return json.dumps(
                {
                    "error": f"CSV '{safe_name}' not found.",
                    "available_csvs": sorted(available.keys()),
                }
            )
        try:
            df = pd.read_csv(target, keep_default_na=False)
            filtered = df
            if query_value.strip():
                needle = query_value.strip().lower()
                if column.strip() and column in df.columns:
                    mask = df[column].astype(str).str.lower().str.contains(needle, regex=False)
                else:
                    mask = df.apply(
                        lambda row: any(needle in str(val).lower() for val in row.values),
                        axis=1,
                    )
                filtered = df[mask]
            capped = filtered.head(max(1, min(limit, 25)))
            return json.dumps(
                {
                    "filename": target.name,
                    "total_matches": int(len(filtered)),
                    "columns": [str(c) for c in df.columns],
                    "rows": capped.to_dict(orient="records"),
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps({"error": f"CSV lookup failed: {exc}"})

    return csv_lookup


def build_public_http_api_tool(settings: Settings | None = None) -> Callable[[str, str], str]:
    """Create a safe read-only GET tool pinned to a configurable public base URL."""
    cfg = settings or get_settings()

    def public_http_api(endpoint_path: str = "latest", params_json: str = "") -> str:
        """Query the configured safe read-only public HTTP API endpoint (e.g., currency rates)."""
        clean_path = endpoint_path.strip().lstrip("/")
        if "://" in clean_path or ".." in clean_path or clean_path.startswith("//"):
            return json.dumps({"error": "Absolute URLs or traversal paths are disallowed."})
        base = cfg.public_http_tool_base_url.rstrip("/")
        url = f"{base}/{clean_path}" if clean_path else base
        params: Dict[str, Any] = {}
        if params_json.strip():
            try:
                loaded = json.loads(params_json)
                if isinstance(loaded, dict):
                    params = loaded
            except json.JSONDecodeError:
                return json.dumps({"error": "params_json must be valid JSON object."})
        try:
            with httpx.Client(timeout=cfg.public_http_tool_timeout_seconds) as client:
                resp = client.get(url, params=params)
                resp.raise_for_status()
                data = resp.json()
                return json.dumps({"url": str(resp.url), "status": resp.status_code, "data": data})
        except Exception as exc:
            return json.dumps({"error": f"HTTP tool request failed: {exc}", "url": url})

    return public_http_api

