"""Configurable sentence- and row-aware document chunking."""

from __future__ import annotations

import re
from typing import List

from app.models import ChunkingConfig, DocumentChunk, ParsedDocument

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _chunk_text_segments(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text into chunks respecting sentence/paragraph boundaries with overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    segments = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    chunks: List[str] = []
    current = ""

    for seg in segments:
        if len(seg) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            step = max(50, chunk_size - chunk_overlap)
            for start in range(0, len(seg), step):
                part = seg[start : start + chunk_size].strip()
                if part:
                    chunks.append(part)
            continue

        candidate = f"{current} {seg}".strip() if current else seg
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
                if chunk_overlap > 0 and len(current) > chunk_overlap:
                    overlap_tail = current[-chunk_overlap:].lstrip()
                    current = f"{overlap_tail} {seg}".strip()
                    if len(current) > chunk_size:
                        current = seg
                else:
                    current = seg
            else:
                current = seg

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_document(doc: ParsedDocument, config: ChunkingConfig) -> List[DocumentChunk]:
    """Chunk a ParsedDocument while preserving page numbers or CSV row ranges."""
    chunks: List[DocumentChunk] = []
    idx = 0

    if doc.file_type == "pdf" and doc.pages:
        for page in doc.pages:
            page_num = page.get("page_number")
            page_text = (page.get("text") or "").strip()
            if not page_text:
                continue
            for seg in _chunk_text_segments(page_text, config.chunk_size, config.chunk_overlap):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.filename}::p{page_num}::c{idx}",
                        source_file=doc.filename,
                        file_type=doc.file_type,
                        chunk_index=idx,
                        text=seg,
                        page_number=page_num,
                        token_estimate=_estimate_tokens(seg),
                        metadata={"page_number": page_num},
                    )
                )
                idx += 1
        return chunks

    if doc.file_type == "csv" and doc.csv_records:
        # Group CSV rows cleanly into chunks within chunk_size while tracking row ranges
        header = f"CSV Source: {doc.filename} | Columns: {', '.join(doc.columns)}"
        current_lines: List[str] = [header]
        start_row = 1
        for r_idx, row in enumerate(doc.csv_records, start=1):
            row_str = f"Row {r_idx}: " + "; ".join(
                f"{col}={row.get(col, '')}" for col in doc.columns if str(row.get(col, "")).strip() != ""
            )
            tentative = "\n".join(current_lines + [row_str])
            if len(tentative) > config.chunk_size and len(current_lines) > 1:
                body = "\n".join(current_lines)
                row_range = f"{start_row}-{r_idx - 1}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.filename}::rows{row_range}::c{idx}",
                        source_file=doc.filename,
                        file_type=doc.file_type,
                        chunk_index=idx,
                        text=body,
                        row_range=row_range,
                        token_estimate=_estimate_tokens(body),
                        metadata={"row_range": row_range},
                    )
                )
                idx += 1
                current_lines = [header, row_str]
                start_row = r_idx
            else:
                current_lines.append(row_str)

        if len(current_lines) > 1:
            body = "\n".join(current_lines)
            row_range = f"{start_row}-{len(doc.csv_records)}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.filename}::rows{row_range}::c{idx}",
                    source_file=doc.filename,
                    file_type=doc.file_type,
                    chunk_index=idx,
                    text=body,
                    row_range=row_range,
                    token_estimate=_estimate_tokens(body),
                    metadata={"row_range": row_range},
                )
            )
        return chunks

    for seg in _chunk_text_segments(doc.text, config.chunk_size, config.chunk_overlap):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc.filename}::c{idx}",
                source_file=doc.filename,
                file_type=doc.file_type,
                chunk_index=idx,
                text=seg,
                token_estimate=_estimate_tokens(seg),
            )
        )
        idx += 1
    return chunks


def chunk_documents(docs: List[ParsedDocument], config: ChunkingConfig) -> List[DocumentChunk]:
    """Chunk a collection of ParsedDocuments."""
    all_chunks: List[DocumentChunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, config))
    return all_chunks

