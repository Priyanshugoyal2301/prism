"""
retrieval/bm25.py — BM25 sparse retrieval index.

Uses rank_bm25 (BM25Okapi variant). Fully CPU-bound and LangChain-free.
"""

from __future__ import annotations

import re
from typing import Optional

from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.schemas import Chunk, RetrievalResult


_STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "at",
    "is", "are", "was", "were", "what", "when", "where", "which", "who",
    "how", "does", "do", "did", "can", "could", "i", "me", "my", "we",
    "you", "it", "this", "that", "with", "from", "by", "be", "been",
}


def _stem(token: str) -> str:
    """Crude suffix stripping so close/closes/closing and open/opening match."""
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    if token.endswith("e") and len(token) > 3:
        token = token[:-1]
    return token


def _tokenize(text: str) -> list[str]:
    """Whitespace tokeniser with stopwords + light stemming. No dependencies."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return [_stem(t) for t in text.split() if len(t) > 1 and t not in _STOPWORDS]


class BM25Index:
    """
    BM25 retrieval index over corpus chunks.
    Build once; query many times.
    """

    def __init__(self) -> None:
        cfg = get_settings()
        self._k1 = cfg.bm25_k1
        self._b = cfg.bm25_b
        self._index: Optional[BM25Okapi] = None
        self._chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        """Build the BM25 index from a list of chunks."""
        self._chunks = chunks
        if not chunks:
            self._index = None
            print("[BM25Index] No chunks; sparse retrieval unavailable.")
            return
        # Index title + heading alongside the body: users ask about "the bakery"
        # even when the section body only says "we open at seven".
        corpus_tokens = [
            _tokenize(' '.join([c.metadata.get('title', '')] * 3 + [c.metadata.get('heading', '')] * 2 + [c.text]))
            for c in chunks
        ]
        self._index = BM25Okapi(corpus_tokens, k1=self._k1, b=self._b)

    def query(self, text: str, top_k: int = 20) -> list[RetrievalResult]:
        """Return top-k chunks ranked by BM25 score."""
        if self._index is None or not self._chunks:
            return []
        from app.query_lang import expand_query
        query_tokens = _tokenize(expand_query(text))
        if not query_tokens:
            return []

        scores = self._index.get_scores(query_tokens)
        # Top-k via argpartition (O(n)) instead of full sort (O(n log n));
        # matters once the corpus grows past a few thousand chunks.
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        if k < len(scores):
            import numpy as np

            part = np.argpartition(-scores, k - 1)[:k]
            top_indices = sorted(part.tolist(), key=lambda i: scores[i], reverse=True)
        else:
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: list[RetrievalResult] = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            results.append(RetrievalResult(
                chunk=self._chunks[idx],
                bm25_score=float(scores[idx]),
                dense_score=0.0,
                rrf_score=0.0,
            ))
        if results or len(self._chunks) >= 50:
            return results
        # Tiny corpora (a single uploaded document): BM25 IDF collapses to
        # ~0 for terms in every chunk, so every score is <= 0 and search
        # would return nothing. Fall back to plain token overlap.
        q = set(query_tokens)
        scored = []
        for chunk in self._chunks:
            hay = set(_tokenize(' '.join([chunk.metadata.get('title', ''),
                                           chunk.metadata.get('heading', ''),
                                           chunk.text])))
            overlap = len(q & hay)
            if overlap:
                scored.append((overlap / len(q), chunk))
        scored.sort(key=lambda s: s[0], reverse=True)
        return [RetrievalResult(chunk=c, bm25_score=float(s))
                for s, c in scored[:top_k]]
