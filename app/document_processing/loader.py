"""Safe document ingestion and extraction for PDF, CSV, TXT, MD, and JSON files."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, List, Tuple

import fitz  # PyMuPDF
import pandas as pd

from app.config import Settings, get_settings
from app.models import DocumentFileInfo, ParsedDocument


class DocumentValidationError(ValueError):
    """Raised when uploaded file violates type, size, or path safety checks."""


SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Prevent path traversal and strip unsafe characters."""
    base = Path(filename).name
    if not base or base in {".", ".."}:
        raise DocumentValidationError("Invalid empty or traversal filename.")
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        raise DocumentValidationError(f"Filename '{filename}' has no valid characters.")
    return cleaned


def validate_upload(
    filename: str,
    content_bytes: bytes,
    settings: Optional[Settings] = None,
) -> Tuple[str, str]:
    """Validate extension, non-empty payload, and file size limit."""
    cfg = settings or get_settings()
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in cfg.allowed_extensions:
        raise DocumentValidationError(
            f"Unsupported file type '{ext}' for '{safe_name}'. Allowed: {', '.join(cfg.allowed_extensions)}"
        )
    if len(content_bytes) == 0:
        raise DocumentValidationError(f"Uploaded file '{safe_name}' is empty.")
    if len(content_bytes) > cfg.max_upload_bytes:
        raise DocumentValidationError(
            f"File '{safe_name}' exceeds {cfg.max_upload_file_mb} MB limit."
        )
    return safe_name, ext


def save_uploaded_bytes(
    project_upload_dir: Path,
    filename: str,
    content_bytes: bytes,
    settings: Optional[Settings] = None,
) -> Path:
    """Persist validated bytes safely inside the project's upload directory."""
    safe_name, _ = validate_upload(filename, content_bytes, settings)
    project_upload_dir.mkdir(parents=True, exist_ok=True)
    target = (project_upload_dir / safe_name).resolve()
    root = project_upload_dir.resolve()
    if root not in target.parents:
        raise DocumentValidationError("Resolved path escapes upload root.")
    target.write_bytes(content_bytes)
    return target


def extract_pdf(file_path: Path) -> ParsedDocument:
    """Extract text page-by-page using PyMuPDF."""
    raw_bytes = file_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    pages = []
    text_parts = []
    with fitz.open(str(file_path)) as doc:
        for idx, page in enumerate(doc, start=1):
            page_text = (page.get_text("text") or "").strip()
            pages.append({"page_number": idx, "text": page_text})
            if page_text:
                text_parts.append(f"[Page {idx}]\n{page_text}")
    return ParsedDocument(
        filename=file_path.name,
        file_type="pdf",
        sha256=sha,
        size_bytes=len(raw_bytes),
        text="\n\n".join(text_parts),
        pages=pages,
        metadata={"page_count": len(pages)},
    )


def extract_csv(file_path: Path) -> ParsedDocument:
    """Extract structured rows and readable textual records using pandas."""
    raw_bytes = file_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    df = pd.read_csv(file_path, keep_default_na=False)
    columns = [str(c) for c in df.columns.tolist()]
    records = df.to_dict(orient="records")

    lines = [f"CSV File: {file_path.name} | Columns: {', '.join(columns)}"]
    for idx, row in enumerate(records, start=1):
        pairs = "; ".join(f"{col}: {row[col]}" for col in columns if str(row[col]).strip() != "")
        lines.append(f"[Row {idx}] {pairs}")

    return ParsedDocument(
        filename=file_path.name,
        file_type="csv",
        sha256=sha,
        size_bytes=len(raw_bytes),
        text="\n".join(lines),
        csv_records=records,
        columns=columns,
        metadata={"row_count": len(records), "columns": columns},
    )


def extract_text_or_json(file_path: Path) -> ParsedDocument:
    """Extract plain text, Markdown, or JSON safely without code execution."""
    raw_bytes = file_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    ext = file_path.suffix.lower().lstrip(".")
    decoded = raw_bytes.decode("utf-8", errors="replace").strip()
    if ext == "json":
        try:
            parsed_json = json.loads(decoded)
            decoded = json.dumps(parsed_json, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    return ParsedDocument(
        filename=file_path.name,
        file_type=ext,
        sha256=sha,
        size_bytes=len(raw_bytes),
        text=decoded,
        metadata={"line_count": len(decoded.splitlines())},
    )


def load_document(file_path: Path) -> ParsedDocument:
    """Dispatch document extraction by file extension."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(file_path)
    if ext == ".csv":
        return extract_csv(file_path)
    if ext in {".txt", ".md", ".json"}:
        return extract_text_or_json(file_path)
    raise DocumentValidationError(f"Unsupported extension: {ext}")


def load_directory(folder: Path, settings: Optional[Settings] = None) -> List[ParsedDocument]:
    """Load all supported documents from a directory safely."""
    cfg = settings or get_settings()
    if not folder.exists():
        return []
    docs: List[ParsedDocument] = []
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in cfg.allowed_extensions
    )
    for file_path in files[: cfg.max_files_per_agent]:
        docs.append(load_document(file_path))
    return docs


def summarize_documents(docs: Iterable[ParsedDocument]) -> List[DocumentFileInfo]:
    """Build lightweight metadata summaries for API responses and intake inspection."""
    summaries: List[DocumentFileInfo] = []
    for doc in docs:
        preview = doc.text[:600].strip()
        summaries.append(
            DocumentFileInfo(
                filename=doc.filename,
                file_type=doc.file_type,
                size_bytes=doc.size_bytes,
                sha256=doc.sha256,
                char_count=len(doc.text),
                page_count=doc.metadata.get("page_count"),
                row_count=doc.metadata.get("row_count"),
                columns=doc.columns,
                preview=preview,
            )
        )
    return summaries

