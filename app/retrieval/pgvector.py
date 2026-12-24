"""Optional persistent vector store backed by Postgres + pgvector.

Enabled only when ``DATABASE_URL`` is set (and the optional ``psycopg``
package is installed: ``pip install 'psycopg[binary]'``). With no
DATABASE_URL prism keeps the in-memory BM25/FAISS index exactly as
before — that remains the right default below ~50k chunks and on
free-tier hosting. The adapter stores chunks + embeddings, upserts by
(collection, chunk_id), and answers dense kNN with the ``<=>`` cosine
operator; BM25 stays in-process, RRF fusion is unchanged.

Status: code + schema + mocked unit tests ship in-repo; it has NOT been
load-tested against a live Postgres in this repo's CI (no database
service there), so treat first deployment as a staging exercise. See
docs/deployment.md.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

from app.config import get_settings
from app.schemas import Chunk, RetrievalResult

SCHEMA_SQL = (Path(__file__).with_name("pgvector_schema.sql").read_text(encoding="utf-8")
              if Path(__file__).with_name("pgvector_schema.sql").exists() else "")

UPSERT_SQL = """
INSERT INTO prism_chunks (collection, chunk_id, doc_id, section, title, heading, body, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (collection, chunk_id) DO UPDATE SET
  doc_id = EXCLUDED.doc_id, section = EXCLUDED.section,
  title = EXCLUDED.title, heading = EXCLUDED.heading,
  body = EXCLUDED.body, embedding = EXCLUDED.embedding
"""

SEARCH_SQL = """
SELECT chunk_id, doc_id, section, title, heading, body,
       1 - (embedding <=> %s::vector) AS score
FROM prism_chunks
WHERE collection = %s AND embedding IS NOT NULL
ORDER BY embedding <=> %s::vector
LIMIT %s
"""


def _vector_literal(embedding) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in embedding) + "]"


class PgVectorStore:
    """Thin adapter; ``connect`` is injectable so tests use a fake DB-API
    connection and never need a live Postgres."""

    def __init__(self, database_url: str, connect: Callable | None = None,
                 collection: str = "default") -> None:
        self._url = database_url
        self._connect = connect
        self.collection = collection
        self._conn = None

    @property
    def enabled(self) -> bool:
        return bool(self._url)

    def _connection(self):
        if self._conn is None:
            if self._connect is not None:
                self._conn = self._connect(self._url)
            else:
                try:
                    import psycopg
                except ImportError:
                    raise RuntimeError(
                        "DATABASE_URL is set but psycopg is not installed — "
                        "pip install 'psycopg[binary]' or unset DATABASE_URL "
                        "to use the in-memory index."
                    ) from None
                self._conn = psycopg.connect(self._url)
        return self._conn

    def init_schema(self) -> None:
        conn = self._connection()
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
        conn.commit()

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must align")
        conn = self._connection()
        rows = [
            (self.collection, c.chunk_id, c.doc_id, c.section,
             c.metadata.get("title", ""), c.metadata.get("heading", ""),
             c.text, _vector_literal(e))
            for c, e in zip(chunks, embeddings)
        ]
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, rows)
        conn.commit()
        return len(rows)

    def query(self, embedding, top_k: int = 20,
              collection: str | None = None) -> list[RetrievalResult]:
        conn = self._connection()
        vec = _vector_literal(embedding)
        with conn.cursor() as cur:
            cur.execute(SEARCH_SQL, (vec, collection or self.collection, vec, int(top_k)))
            rows = cur.fetchall()
        results = []
        for chunk_id, doc_id, section, title, heading, body, score in rows:
            results.append(RetrievalResult(
                chunk=Chunk(chunk_id=chunk_id, doc_id=doc_id, section=section,
                            text=body, token_count=len(body.split()),
                            metadata={"title": title, "heading": heading}),
                dense_score=float(score),
            ))
        return results

    def count(self, collection: str | None = None) -> int:
        conn = self._connection()
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM prism_chunks WHERE collection = %s",
                        (collection or self.collection,))
            return int(cur.fetchone()[0])


_store: Optional[PgVectorStore] = None


def get_pgvector_store() -> Optional[PgVectorStore]:
    """None when DATABASE_URL is unset — the in-memory index is the store."""
    global _store
    cfg = get_settings()
    if not cfg.database_url.strip():
        return None
    if _store is None:
        _store = PgVectorStore(cfg.database_url.strip())
    return _store
