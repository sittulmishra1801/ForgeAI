"""FAISS vector store with persistence and hybrid keyword scoring."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np

from app.models import DocumentChunk, RetrievalConfig, RetrievedChunk
from app.retrieval.embeddings import EmbedderProtocol, get_embedder

WORD_RE = re.compile(r"[a-z0-9_-]{2,}")


def _keyword_overlap_score(query: str, text: str) -> float:
    q_terms = set(WORD_RE.findall(query.lower()))
    if not q_terms:
        return 0.0
    t_terms = set(WORD_RE.findall(text.lower()))
    # Give extra weight to exact alphanumeric codes like SP-104 or HR-02
    matches = q_terms & t_terms
    if not matches:
        return 0.0
    return len(matches) / len(q_terms)


class FaissVectorStore:
    """Lightweight persistent FAISS index paired with chunk metadata."""

    def __init__(self, embedder: Optional[EmbedderProtocol] = None):
        self.embedder = embedder or get_embedder()
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[DocumentChunk] = []

    def build(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        if not chunks:
            self.index = faiss.IndexFlatIP(self.embedder.dimension)
            return
        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_texts(texts)
        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            self.build([])
        faiss.write_index(self.index, str(directory / "index.faiss"))
        meta = {
            "embedding_model": self.embedder.model_name,
            "dimension": self.embedder.dimension,
            "chunks": [c.model_dump() for c in self.chunks],
        }
        (directory / "chunks.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        directory: Path,
        embedder: Optional[EmbedderProtocol] = None,
    ) -> "FaissVectorStore":
        meta_path = directory / "chunks.json"
        index_path = directory / "index.faiss"
        if not meta_path.exists() or not index_path.exists():
            raise FileNotFoundError(f"FAISS store not found in {directory}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        emb = embedder or get_embedder(meta.get("embedding_model", "all-MiniLM-L6-v2"))
        store = cls(embedder=emb)
        store.chunks = [DocumentChunk.model_validate(item) for item in meta.get("chunks", [])]
        store.index = faiss.read_index(str(index_path))
        return store

    def search(
        self,
        query: str,
        config: RetrievalConfig,
    ) -> Tuple[List[RetrievedChunk], float]:
        t0 = time.perf_counter()
        if self.index is None or not self.chunks:
            return [], 0.0

        q_vec = self.embedder.embed_texts([query])
        if q_vec.dtype != np.float32:
            q_vec = q_vec.astype(np.float32)
        faiss.normalize_L2(q_vec)

        candidate_k = min(len(self.chunks), max(config.top_k * 3, config.top_k))
        scores, indices = self.index.search(q_vec, candidate_k)

        scored: List[Tuple[float, DocumentChunk]] = []
        for sim, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[int(idx)]
            kw = _keyword_overlap_score(query, chunk.text)
            combined = float(sim) + config.hybrid_keyword_boost * kw
            scored.append((combined, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: List[RetrievedChunk] = []
        for score, chunk in scored[: config.top_k]:
            if score < config.similarity_threshold and len(results) > 0:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source_file=chunk.source_file,
                    text=chunk.text,
                    score=round(score, 4),
                    page_number=chunk.page_number,
                    row_range=chunk.row_range,
                    metadata=chunk.metadata,
                )
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return results, latency_ms

