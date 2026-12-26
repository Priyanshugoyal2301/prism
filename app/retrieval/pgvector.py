"""Postgres + pgvector persistent store — the production retrieval backend.

Enabled when DATABASE_URL is set (optional ``psycopg[binary]`` +
``psycopg_pool``). Ingest writes chunks + batch embeddings here; the
pipeline's dense leg routes through it (HNSW cosine kNN), optionally
fused with Postgres full-text search (tsvector/tsquery) and the
in-process BM25 leg via RRF. Collections are a column, so every query
is collection-scoped in SQL.

Honest status: code-complete and unit/integration-tested against a fake
DB-API layer; NOT yet load-tested against live Postgres in CI (no DB
service there). First production deploy = staging exercise: run
``python -m app.retrieval.pgvector init`` then ingest, then smoke /ask.
See docs/production.md.
"""
from __future__ import annotations

import argparse
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from app.config import get_settings
from app.observability import get_metrics, log_event
from app.schemas import Chunk, RetrievalResult

SCHEMA_SQL = (Path(__file__).with_name("pgvector_schema.sql").read_text(encoding="utf-8")
              if Path(__file__).with_name("pgvector_schema.sql").exists() else "")

UPSERT_SQL = """
INSERT INTO prism_chunks (collection, chunk_id, doc_id, section, title, heading, body, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (collection, chunk_id) DO UPDATE SET
  doc_id = EXCLUDED.doc_id, section = EXCLUDED.section,
  title = EXCLUDED.title, heading = EXCLUDED.heading,
  body = EXCLUDED.body, embedding = EXCLUDED.embedding,
  updated_at = now()
"""

SEARCH_SQL = """
SELECT chunk_id, doc_id, section, title, heading, body,
       1 - (embedding <=> %s::vector) AS score
FROM prism_chunks
WHERE collection = %s AND embedding IS NOT NULL
ORDER BY embedding <=> %s::vector
LIMIT %s
"""

# Full-text leg: websearch_to_tsquery tolerates raw user phrasing.
FTS_SQL = """
SELECT chunk_id, doc_id, section, title, heading, body,
       ts_rank_cd(body_tsv, websearch_to_tsquery('english', %s)) AS score
FROM prism_chunks
WHERE collection = %s
  AND body_tsv @@ websearch_to_tsquery('english', %s)
ORDER BY score DESC
LIMIT %s
"""


def _vector_literal(embedding) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in embedding) + "]"


def _row_to_result(row, *, dense: bool) -> RetrievalResult:
    chunk_id, doc_id, section, title, heading, body, score = row
    return RetrievalResult(
        chunk=Chunk(chunk_id=chunk_id, doc_id=doc_id, section=section,
                    text=body, token_count=len(body.split()),
                    metadata={"title": title, "heading": heading}),
        dense_score=float(score) if dense else 0.0,
        bm25_score=0.0 if dense else float(score),
    )


class PgVectorStore:
    """Pooled adapter; ``connect`` injectable for fake-DB tests.

    Production path uses psycopg_pool.ConnectionPool (DB_POOL_MIN/MAX);
    without psycopg_pool it falls back to one lock-guarded connection.
    """

    def __init__(self, database_url: str, connect: Callable | None = None,
                 collection: str = "default", pool=None) -> None:
        self._url = database_url
        self._connect = connect
        self.collection = collection
        self._pool = pool
        self._conn = None
        self._lock = threading.Lock()
        cfg = get_settings()
        self._dim = cfg.embedding_dim
        self._timeout_ms = cfg.db_statement_timeout_ms

    @property
    def enabled(self) -> bool:
        return bool(self._url)

    # ── connection handling ──────────────────────────────────────────────
    def _open_pool(self):
        cfg = get_settings()
        try:
            from psycopg_pool import ConnectionPool
        except ImportError:
            return None
        pool = ConnectionPool(
            self._url, min_size=cfg.db_pool_min, max_size=cfg.db_pool_max,
            kwargs={"options": f"-c statement_timeout={self._timeout_ms}"},
            open=True)
        return pool

    @contextmanager
    def _cursor(self) -> Iterator:
        if self._connect is not None:  # tests / injected fake
            if self._conn is None:
                self._conn = self._connect(self._url)
            with self._conn.cursor() as cur:
                yield cur
            self._conn.commit()
            return
        if self._pool is None:
            self._pool = self._open_pool()
        if self._pool is not None:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    yield cur
                conn.commit()
            return
        # Single-connection fallback (psycopg_pool not installed).
        with self._lock:
            if self._conn is None:
                try:
                    import psycopg
                except ImportError:
                    raise RuntimeError(
                        "DATABASE_URL is set but psycopg is not installed — "
                        "pip install 'psycopg[binary,pool]' or unset "
                        "DATABASE_URL to use the in-memory index.") from None
                self._conn = psycopg.connect(
                    self._url,
                    options=f"-c statement_timeout={self._timeout_ms}")
            with self._conn.cursor() as cur:
                yield cur
            self._conn.commit()

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
            except Exception:
                pass
            self._pool = None
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    # ── schema / ingest ──────────────────────────────────────────────────
    def init_schema(self) -> None:
        with self._cursor() as cur:
            cur.execute(SCHEMA_SQL)
        log_event("pgvector_schema_ready", "pgvector schema applied")

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list,
                      collection: str | None = None) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must align")
        for e in embeddings:
            if e is not None and len(e) != self._dim:
                raise ValueError(
                    f"embedding dim {len(e)} != EMBEDDING_DIM {self._dim}; "
                    "schema vector(N) and model must agree")
        rows = [
            (collection or self.collection, c.chunk_id, c.doc_id, c.section,
             c.metadata.get("title", ""), c.metadata.get("heading", ""),
             c.text, _vector_literal(e) if e is not None else None)
            for c, e in zip(chunks, embeddings)
        ]
        with self._cursor() as cur:
            cur.executemany(UPSERT_SQL, rows)
        get_metrics().inc("prism_pgvector_upserts_total", float(len(rows)))
        return len(rows)

    def delete_stale(self, collection: str, keep_chunk_ids) -> None:
        """Delete rows in ``collection`` whose chunk_id is not kept.

        Re-ingesting a corpus must not leave deleted/renamed documents
        searchable via the dense/FTS legs. Called by ingest_to_db
        after upserting the fresh set (replace semantics).
        """
        keep = list(dict.fromkeys(keep_chunk_ids))
        with self._cursor() as cur:
            if keep:
                cur.execute(
                    "DELETE FROM prism_chunks WHERE collection = %s "
                    "AND chunk_id <> ALL(%s)", (collection, keep))
            else:
                cur.execute(
                    "DELETE FROM prism_chunks WHERE collection = %s",
                    (collection,))

    def delete_collection(self, collection: str) -> None:
        with self._cursor() as cur:
            cur.execute("DELETE FROM prism_chunks WHERE collection = %s",
                        (collection,))

    # ── query legs ───────────────────────────────────────────────────────
    def query(self, embedding, top_k: int = 20,
              collection: str | None = None) -> list[RetrievalResult]:
        vec = _vector_literal(embedding)
        with self._cursor() as cur:
            cur.execute(SEARCH_SQL,
                        (vec, collection or self.collection, vec, int(top_k)))
            rows = cur.fetchall()
        return [_row_to_result(r, dense=True) for r in rows]

    def query_text(self, text: str, top_k: int = 20,
                   collection: str | None = None) -> list[RetrievalResult]:
        from app.query_lang import expand_query
        text = expand_query(text)
        with self._cursor() as cur:
            cur.execute(FTS_SQL, (text, collection or self.collection,
                                  text, int(top_k)))
            rows = cur.fetchall()
        return [_row_to_result(r, dense=False) for r in rows]

    def count(self, collection: str | None = None) -> int:
        with self._cursor() as cur:
            cur.execute("SELECT count(*) FROM prism_chunks WHERE collection = %s",
                        (collection or self.collection,))
            return int(cur.fetchone()[0])

    def list_collections(self) -> list[dict]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT collection, count(*) FROM prism_chunks "
                "GROUP BY collection ORDER BY collection")
            return [{"name": name, "chunks": int(n)}
                    for name, n in cur.fetchall()]

    def ping(self) -> bool:
        try:
            with self._cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return True
        except Exception as e:
            log_event("pgvector_ping_failed", str(e))
            return False


class PgVectorDenseIndex:
    """DenseIndex-shaped adapter so the pipeline needs no special cases.

    query(text) embeds (batch model) then kNNs in Postgres, scoped to
    one collection. embed_query delegates to the shared embedder so
    controller drift / verifier cosine keep working.
    """

    def __init__(self, store: PgVectorStore, collection: str = "default",
                 embedder=None) -> None:
        self._store = store
        self.collection = collection
        self._embedder = embedder
        self.available = True
        self.unavailable_reason = ""

    def _emb(self):
        if self._embedder is None:
            from app.retrieval.dense import get_embedder
            self._embedder = get_embedder()
        return self._embedder

    def embed_query(self, text: str):
        return self._emb().embed_query(text)

    def embed_texts(self, texts: list[str]) -> list:
        return self._emb().embed_texts(texts)

    def query(self, text: str, top_k: int = 20) -> list[RetrievalResult]:
        try:
            vec = self._emb().embed_query(text)
            return self._store.query(vec, top_k=top_k,
                                     collection=self.collection)
        except Exception as e:
            self.available = False
            self.unavailable_reason = f"{type(e).__name__}: {e}"
            log_event("pgvector_query_failed", self.unavailable_reason)
            return []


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


def ingest_to_db(docs: list[dict], collection: str = "default",
                 store: PgVectorStore | None = None, embedder=None,
                 replace: bool = True) -> int:
    """Chunk docs, batch-embed, upsert into pgvector. Returns chunk count.

    Replace semantics by default: after upserting, rows in the
    collection that are not part of this ingest are deleted, so
    removed documents stop being searchable. Pass replace=False for
    an additive ingest.
    """
    from app.collections import docs_to_chunks
    store = store or get_pgvector_store()
    if store is None:
        raise RuntimeError("DATABASE_URL is not set")
    if embedder is None:
        from app.retrieval.dense import get_embedder
        embedder = get_embedder()
    chunks = docs_to_chunks(docs)
    store.init_schema()
    total = 0
    batch = get_settings().embedding_batch_size
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        embeddings = embedder.embed_texts([c.text for c in part])
        total += store.upsert_chunks(part, embeddings, collection=collection)
    if replace:
        store.delete_stale(collection, [c.chunk_id for c in chunks])
    return total


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.retrieval.pgvector")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="Apply schema (extension, table, indexes)")
    sub.add_parser("ping", help="Check connectivity")
    sub.add_parser("collections", help="List collections + chunk counts")
    c = sub.add_parser("count")
    c.add_argument("--collection", default="default")
    d = sub.add_parser("delete-collection")
    d.add_argument("name")
    args = ap.parse_args(argv)
    store = get_pgvector_store()
    if store is None:
        print("DATABASE_URL is not set")
        return 1
    if args.cmd == "init":
        store.init_schema()
        print("schema applied")
    elif args.cmd == "ping":
        ok = store.ping()
        print("ok" if ok else "unreachable")
        return 0 if ok else 1
    elif args.cmd == "collections":
        for row in store.list_collections():
            print(f"{row['name']}\t{row['chunks']} chunks")
    elif args.cmd == "count":
        print(store.count(args.collection))
    elif args.cmd == "delete-collection":
        store.delete_collection(args.name)
        print(f"deleted {args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
