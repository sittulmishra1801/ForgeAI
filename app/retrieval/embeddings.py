"""Embedding providers for ForgeAI retrieval."""

from __future__ import annotations

import hashlib
import os
import re
from typing import Dict, List, Protocol

import numpy as np

from app.logging_config import logger

TOKEN_RE = re.compile(r"[a-z0-9_]+")


class EmbedderProtocol(Protocol):
    dimension: int
    model_name: str

    def embed_texts(self, texts: List[str]) -> np.ndarray: ...


class DeterministicHashEmbedder:
    """Fast local n-gram + token hash embedder for tests and offline fallback."""

    def __init__(self, dimension: int = 384, model_name: str = "hash-fallback-384"):
        self.dimension = dimension
        self.model_name = model_name

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = TOKEN_RE.findall(text.lower())
            features = list(tokens)
            for i in range(len(tokens) - 1):
                features.append(f"{tokens[i]}_{tokens[i+1]}")
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                matrix[row_idx, idx] += sign
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0:
                matrix[row_idx] /= norm
        return matrix


class SentenceTransformerEmbedder:
    """Local SentenceTransformer embedding provider with in-process model cache."""

    _model_cache: Dict[str, object] = {}

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        if model_name not in self._model_cache:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer model: %s", model_name)
            self._model_cache[model_name] = SentenceTransformer(model_name)
        self._model = self._model_cache[model_name]
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(model_name: str = "all-MiniLM-L6-v2", allow_fallback: bool = True) -> EmbedderProtocol:
    """Return SentenceTransformerEmbedder, or deterministic hash embedder in offline/test mode."""
    if os.getenv("FORGEAI_USE_HASH_EMBEDDINGS", "").lower() in {"1", "true", "yes"}:
        return DeterministicHashEmbedder()
    try:
        return SentenceTransformerEmbedder(model_name=model_name)
    except Exception as exc:
        if not allow_fallback:
            raise
        logger.warning(
            "Could not load SentenceTransformer '%s' (%s); using deterministic local hash embedder.",
            model_name,
            exc,
        )
        return DeterministicHashEmbedder()

