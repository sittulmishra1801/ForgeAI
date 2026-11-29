"""Unit tests for document extraction, security validation, chunking, FAISS retrieval, and tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.document_processing.chunker import chunk_documents
from app.document_processing.loader import (
    DocumentValidationError,
    load_directory,
    save_uploaded_bytes,
    validate_upload,
)
from app.models import ChunkingConfig, RetrievalConfig
from app.retrieval.vector_store import FaissVectorStore
from app.tool_registry.tools import build_csv_lookup_tool, calculator, current_date


def test_pdf_and_txt_extraction(sample_hr_docs: Path):
    docs = load_directory(sample_hr_docs)
    names = {d.filename for d in docs}
    assert names == {"hr_leave_policy.pdf", "hr_benefits.txt"}
    pdf = next(d for d in docs if d.filename == "hr_leave_policy.pdf")
    assert pdf.metadata["page_count"] == 2
    assert "20 days of annual leave" in pdf.text


def test_csv_extraction_and_lookup_tool(tmp_path: Path):
    csv_path = tmp_path / "parts_catalog.csv"
    csv_path.write_text(
        "part_id,name,unit_price,stock\nHV-200,Hydraulic Valve,145.00,18\nBG-105,Steel Bearing,32.50,60\n",
        encoding="utf-8",
    )
    docs = load_directory(tmp_path)
    assert len(docs) == 1
    assert docs[0].file_type == "csv"
    assert docs[0].metadata["row_count"] == 2
    assert "HV-200" in docs[0].text

    lookup = build_csv_lookup_tool(tmp_path)
    res = lookup("parts_catalog.csv", "part_id", "HV-200", 5)
    assert "Hydraulic Valve" in res
    assert "145.0" in res


def test_upload_security_validation(tmp_path: Path, temp_settings):
    with pytest.raises(DocumentValidationError):
        validate_upload("malware.exe", b"mz", temp_settings)
    with pytest.raises(DocumentValidationError):
        validate_upload("empty.txt", b"", temp_settings)
    saved = save_uploaded_bytes(tmp_path / "uploads", "../../evil_name.txt", b"safe content", temp_settings)
    assert saved.name == "evil_name.txt"
    assert saved.parent == (tmp_path / "uploads").resolve()


def test_chunking_and_faiss_retrieval(sample_hr_docs: Path, hash_embedder, tmp_path: Path):
    docs = load_directory(sample_hr_docs)
    chunks = chunk_documents(docs, ChunkingConfig(chunk_size=220, chunk_overlap=40))
    assert len(chunks) >= 2
    assert any(c.page_number == 1 for c in chunks if c.source_file == "hr_leave_policy.pdf")

    store = FaissVectorStore(embedder=hash_embedder)
    store.build(chunks)
    store.save(tmp_path / "vec")

    reloaded = FaissVectorStore.load(tmp_path / "vec", embedder=hash_embedder)
    hits, latency = reloaded.search(
        "How many annual leave days are allowed?",
        RetrievalConfig(embedding_model="hash-fallback-384", top_k=3, similarity_threshold=0.05),
    )
    assert latency >= 0.0
    assert len(hits) >= 1
    assert any("20 days" in h.text for h in hits)


def test_calculator_and_current_date_tools():
    assert '"result": 290' in calculator("2 * 145")
    assert '"error"' in calculator("__import__('os').system('echo hi')")
    date_out = current_date("UTC")
    assert '"iso_datetime"' in date_out

