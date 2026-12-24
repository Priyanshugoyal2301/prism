"""Named document collections + ephemeral per-session upload corpora.

A collection is a self-contained BM25 index (dense stays on the default
corpus, where the embedding model is loaded once). Named collections are
loaded from ``COLLECTIONS_DIR/<name>.json`` at startup (written by
``python -m app.ingest <folder> --collection <name>``) or created at
runtime via the API. Browser uploads land in an ephemeral
``session:<uuid>`` collection that only that session can select, lives
only in memory, and is dropped on clear/reset — in open demo mode an
upload can therefore never pollute the shared demo corpus or another
visitor's answers.

Access control: when ``COLLECTION_TOKENS=name:token,other:token`` is set,
selecting/querying/uploading to that named collection requires its token
(or the admin ``APP_API_TOKEN``). Session collections are bound to their
session id. This is deliberately simple shared-secret scoping, not user
accounts — see docs/security.md.
"""
from __future__ import annotations

import argparse
import hmac
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.config import get_settings
from app.schemas import Chunk

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
DEFAULT = "default"


def valid_name(name: str) -> bool:
    return bool(NAME_RE.match(name or ""))


@dataclass
class Collection:
    name: str
    chunks: list[Chunk] = field(default_factory=list)
    documents: int = 0
    ephemeral: bool = False
    created_at: float = field(default_factory=time.time)
    _bm25: object = field(default=None, repr=False)

    @property
    def is_loaded(self) -> bool:
        return bool(self.chunks)

    @property
    def dense(self):
        # Named collections get pgvector dense search (collection-scoped
        # in SQL) when DATABASE_URL is set; ephemeral session uploads
        # stay BM25-only so private uploads never leave the process.
        if self.ephemeral:
            return None
        from app.retrieval.pgvector import PgVectorDenseIndex, get_pgvector_store
        store = get_pgvector_store()
        if store is None:
            return None
        return PgVectorDenseIndex(store, collection=self.name)

    @property
    def bm25(self):
        if self._bm25 is None:
            from app.retrieval.bm25 import BM25Index
            self._bm25 = BM25Index()
            self._bm25.build(self.chunks)
        return self._bm25

    def info(self) -> dict:
        return {"name": self.name, "documents": self.documents,
                "chunks": len(self.chunks), "ephemeral": self.ephemeral}


def docs_to_chunks(docs: list[dict]) -> list[Chunk]:
    from app.retrieval.index import CorpusLoader, SectionAwareChunker
    cfg = get_settings()
    loader = CorpusLoader(".")
    parsed = [loader._parse_raw_doc(d, Path("upload"), i) for i, d in enumerate(docs)]
    # Unique doc_ids within the collection.
    seen: dict[str, int] = {}
    for doc in parsed:
        seen[doc.doc_id] = seen.get(doc.doc_id, 0) + 1
        if seen[doc.doc_id] > 1:
            doc.doc_id = f"{doc.doc_id}_{seen[doc.doc_id]}"
    return SectionAwareChunker(cfg.chunk_size_tokens, cfg.chunk_overlap_tokens).chunk(parsed)


class CollectionRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._named: dict[str, Collection] = {}
        self._session_collections: dict[str, Collection] = {}
        self._selection: dict[str, str] = {}  # session_id -> collection name

    # ── named collections ────────────────────────────────────────────────
    def create(self, name: str, docs: list[dict] | None = None) -> Collection:
        if not valid_name(name) or name == DEFAULT:
            raise ValueError("collection name must be 1-64 chars: letters, digits, - or _")
        docs = docs or []
        col = Collection(name=name, chunks=docs_to_chunks(docs), documents=len(docs))
        with self._lock:
            self._named[name] = col
        return col

    def add_docs(self, name: str, docs: list[dict]) -> Collection:
        with self._lock:
            col = self._named.get(name)
            if col is None:
                col = Collection(name=name)
                self._named[name] = col
            col.chunks = col.chunks + docs_to_chunks(docs)
            col.documents += len(docs)
            col._bm25 = None
            return col

    def get_named(self, name: str) -> Optional[Collection]:
        return self._named.get(name)

    def list_named(self) -> list[dict]:
        return [c.info() for c in sorted(self._named.values(), key=lambda c: c.name)]

    def load_dir(self, directory: str) -> int:
        path = Path(directory)
        if not path.is_dir():
            return 0
        loaded = 0
        for f in sorted(path.glob("*.json")):
            if not valid_name(f.stem):
                continue
            try:
                raw = json.loads(f.read_text(encoding="utf-8"))
                docs = raw if isinstance(raw, list) else [raw]
                self.create(f.stem, docs)
                loaded += 1
            except Exception as e:
                print(f"[Collections] Warning: skipped {f.name}: {e}")
        return loaded

    # ── session uploads / selection ──────────────────────────────────────
    def set_session_docs(self, session_id: str, docs: list[dict], append: bool = False) -> Collection:
        with self._lock:
            existing = self._session_collections.get(session_id)
            if append and existing is not None:
                existing.chunks = existing.chunks + docs_to_chunks(docs)
                existing.documents += len(docs)
                existing._bm25 = None
                col = existing
            else:
                col = Collection(name=f"session:{session_id[:8]}",
                                 chunks=docs_to_chunks(docs),
                                 documents=len(docs), ephemeral=True)
                self._session_collections[session_id] = col
            self._selection[session_id] = col.name
            return col

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._session_collections.pop(session_id, None)
            self._selection.pop(session_id, None)

    def select(self, session_id: str, name: str) -> str:
        if name == DEFAULT:
            with self._lock:
                self._selection.pop(session_id, None)
            return DEFAULT
        if name.startswith("session:"):
            if session_id not in self._session_collections:
                raise ValueError("no uploaded documents in this session")
            with self._lock:
                self._selection[session_id] = self._session_collections[session_id].name
            return self._selection[session_id]
        if name not in self._named:
            raise ValueError(f"unknown collection: {name}")
        with self._lock:
            self._selection[session_id] = name
        return name

    def selected_name(self, session_id: str) -> str:
        return self._selection.get(session_id, DEFAULT)

    def index_for_session(self, session_id: str):
        """Index-like object (chunks/bm25/dense/is_loaded) for the pipeline."""
        name = self._selection.get(session_id, DEFAULT)
        if name == DEFAULT:
            from app.retrieval.index import get_index_manager
            return get_index_manager()
        if name.startswith("session:"):
            col = self._session_collections.get(session_id)
            if col is not None:
                return col
        col = self._named.get(name)
        if col is not None:
            return col
        from app.retrieval.index import get_index_manager
        return get_index_manager()


_registry: Optional[CollectionRegistry] = None


def get_registry() -> CollectionRegistry:
    global _registry
    if _registry is None:
        _registry = CollectionRegistry()
    return _registry


def collection_token_ok(name: str, presented: str) -> bool:
    """True if no per-collection token is configured, or it matches.

    The admin APP_API_TOKEN always works. Session/default collections are
    not token-scoped here (session binding / global auth cover them).
    """
    cfg = get_settings()
    if presented.startswith("prism_"):
        from app.apikeys import get_api_key_store
        key = get_api_key_store().verify(presented)
        return bool(key and key.allows("query", name))
    if name in (DEFAULT,) or name.startswith("session:"):
        return True
    scopes = {}
    for pair in (cfg.collection_tokens or "").split(","):
        if ":" in pair:
            k, v = pair.split(":", 1)
            scopes[k.strip()] = v.strip()
    expected = scopes.get(name)
    if not expected:
        return True
    if presented and cfg.app_api_token and hmac.compare_digest(presented, cfg.app_api_token):
        return True
    return bool(presented) and hmac.compare_digest(presented, expected)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.collections",
                                 description="Manage named prism collections on disk.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="List collections in COLLECTIONS_DIR")
    c = sub.add_parser("create", help="Create a collection from a folder of documents")
    c.add_argument("name")
    c.add_argument("source")
    args = ap.parse_args(argv)
    cfg = get_settings()
    directory = Path(cfg.collections_dir)
    if args.cmd == "list":
        if not directory.is_dir():
            print(f"no collections directory yet: {directory}")
            return 0
        for f in sorted(directory.glob("*.json")):
            try:
                docs = json.loads(f.read_text(encoding="utf-8"))
                n = len(docs) if isinstance(docs, list) else 1
                chunks = sum(len(d.get("sections", [])) for d in (docs if isinstance(docs, list) else [docs]))
                print(f"{f.stem}\t{n} documents\t{chunks} chunks")
            except Exception as e:
                print(f"{f.stem}\tunreadable: {e}")
        return 0
    if not valid_name(args.name):
        ap.error("name must be 1-64 chars: letters, digits, - or _")
    from app.ingest import ingest_path
    docs = ingest_path(Path(args.source))
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / f"{args.name}.json"
    out.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote collection '{args.name}' -> {out} (loaded on next server start)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
