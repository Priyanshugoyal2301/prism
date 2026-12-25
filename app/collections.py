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

Incremental updates: ``upsert_docs`` / ``remove_docs`` / ``list_documents``
(and the ``*_session_*`` variants) add, replace, or delete individual
documents in a live collection — no restart and no re-ingest of source
files. Untouched documents keep their exact ``Chunk`` objects. Honest
efficiency note: ``rank_bm25``'s BM25Okapi is immutable and its IDF /
average-length statistics are corpus-global, so a true postings-level
incremental update is not possible without replacing the scorer. Instead
only the mutated collection's BM25 index is invalidated and rebuilt
lazily, on next query, from that collection's in-memory chunk list;
every other collection (and the default demo corpus) keeps its existing
index object untouched. Rebuild cost is O(chunks in this collection)
tokenisation, paid once by the first query after a mutation.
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


def _slug(text: str) -> str:
    """Title slug used as document identity (same shape as ingest slugs)."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def document_id(doc: dict) -> str:
    """Stable identity of an ingest-shaped doc dict.

    Precedence: explicit ``doc_id``, then ``id`` (both as produced /
    accepted by ingest and the corpus loader), else the slug of
    ``title`` (or ``name``). Raises ValueError when none is usable, so an
    anonymous document can never silently collide with another.
    """
    if not isinstance(doc, dict):
        raise ValueError(f"document is not an object: {type(doc).__name__}")
    for key in ("doc_id", "id"):
        value = doc.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    title = doc.get("title") or doc.get("name")
    if title is not None and _slug(str(title)):
        return _slug(str(title))
    raise ValueError("document needs a doc_id/id or a title to identify it")


class _ConsistentDense:
    """Dense handle that never serves chunks removed/replaced in memory.

    pgvector rows are written by the ingest path, not by collection
    mutations, so after an incremental update/delete the database can
    still hold the old chunk text. Filtering tombstoned
    (chunk_id, text) pairs keeps dense results consistent with the
    in-memory collection; newly upserted documents are found by BM25
    immediately and join the dense leg on the next pgvector ingest.
    """

    def __init__(self, inner, collection: "Collection") -> None:
        self._inner = inner
        self._collection = collection

    def __getattr__(self, item):
        return getattr(self._inner, item)

    def query(self, text: str, top_k: int = 20):
        results = self._inner.query(text, top_k=top_k)
        tombstones = self._collection._dense_tombstones
        if not tombstones:
            return results
        return [r for r in results
                if (r.chunk.chunk_id, r.chunk.text) not in tombstones]


@dataclass
class Collection:
    name: str
    chunks: list[Chunk] = field(default_factory=list)
    documents: int = 0
    ephemeral: bool = False
    created_at: float = field(default_factory=time.time)
    _bm25: object = field(default=None, repr=False)
    # Guards the chunk-list swap + lazy BM25 build so a query can never
    # install an index built from a pre-mutation snapshot. Queries that
    # already hold a BM25 object keep querying that consistent snapshot.
    _lock: threading.Lock = field(default_factory=threading.Lock,
                                  repr=False, compare=False)
    _dense_tombstones: set = field(default_factory=set, repr=False,
                                   compare=False)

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
        return _ConsistentDense(
            PgVectorDenseIndex(store, collection=self.name), self)

    @property
    def bm25(self):
        if self._bm25 is None:
            with self._lock:
                if self._bm25 is None:
                    from app.retrieval.bm25 import BM25Index
                    index = BM25Index()
                    index.build(self.chunks)
                    self._bm25 = index
        return self._bm25

    def _replace_chunks(self, chunks: list[Chunk], documents: int,
                        tombstone=(), clear_tombstones=()) -> None:
        """Atomically swap the chunk list and invalidate BM25.

        The old list object is never mutated, so in-flight queries on
        the previous BM25 snapshot stay consistent. Caller must hold the
        registry lock (lock order: registry -> collection).
        """
        with self._lock:
            self.chunks = chunks
            self.documents = documents
            self._bm25 = None
            self._dense_tombstones.update(
                (c.chunk_id, c.text) for c in tombstone)
            self._dense_tombstones.difference_update(
                (c.chunk_id, c.text) for c in clear_tombstones)

    def info(self) -> dict:
        return {"name": self.name, "documents": self.documents,
                "chunks": len(self.chunks), "ephemeral": self.ephemeral}


def _check_chunk_cap(n_chunks: int, name: str) -> None:
    cap = get_settings().collection_max_chunks
    if n_chunks > cap:
        raise ValueError(
            f"collection '{name}' would hold {n_chunks} chunks, over "
            f"the {cap}-chunk limit; split it or raise "
            "COLLECTION_MAX_CHUNKS")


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


def _prepare_upserts(docs: list[dict]) -> list[tuple[str, str, list[Chunk]]]:
    """Chunk incoming docs keyed by document identity, last one wins.

    Unlike ``docs_to_chunks`` this never suffixes duplicate ids: identity
    is the point of an upsert. Raises ValueError (before any mutation)
    for a doc with no identity or no readable content, so a batch is
    applied all-or-nothing.
    """
    from app.retrieval.index import CorpusLoader, SectionAwareChunker
    cfg = get_settings()
    loader = CorpusLoader(".")
    chunker = SectionAwareChunker(cfg.chunk_size_tokens, cfg.chunk_overlap_tokens)
    prepared: dict[str, tuple[str, str, list[Chunk]]] = {}
    for i, doc in enumerate(docs):
        identity = document_id(doc)
        parsed = loader._parse_raw_doc(doc, Path("upload"), i)
        parsed.doc_id = identity
        if not (parsed.title or "").strip():
            parsed.title = identity
        chunks = chunker.chunk([parsed])
        if not chunks:
            raise ValueError(f"document {identity!r} has no readable content")
        prepared[identity] = (identity, parsed.title, chunks)
    return list(prepared.values())


class CollectionRegistry:
    def __init__(self, upload_store=None) -> None:
        # Ephemeral session uploads: shared via Redis when configured
        # (app/shared_state.py), in-memory otherwise. Resolved lazily so
        # importing the registry never opens a connection.
        self._upload_store = upload_store
        self._lock = threading.Lock()
        self._named: dict[str, Collection] = {}
        self._session_collections: dict[str, Collection] = {}
        self._selection: dict[str, str] = {}  # session_id -> collection name

    # ── named collections ────────────────────────────────────────────────
    def create(self, name: str, docs: list[dict] | None = None) -> Collection:
        if not valid_name(name) or name == DEFAULT:
            raise ValueError("collection name must be 1-64 chars: letters, digits, - or _")
        docs = docs or []
        chunks = docs_to_chunks(docs)
        _check_chunk_cap(len(chunks), name)
        col = Collection(name=name, chunks=chunks, documents=len(docs))
        with self._lock:
            self._named[name] = col
        return col

    def add_docs(self, name: str, docs: list[dict]) -> Collection:
        with self._lock:
            col = self._named.get(name)
            if col is None:
                col = Collection(name=name)
                self._named[name] = col
            new_chunks = col.chunks + docs_to_chunks(docs)
            _check_chunk_cap(len(new_chunks), name)
            col._replace_chunks(new_chunks, col.documents + len(docs))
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

    # ── incremental document updates ───────────────────────────────────
    # Identity: document_id() — explicit doc_id/id, else title slug.
    # Matching an incoming doc (or a removal identifier) against existing
    # documents: exact doc_id first; otherwise a title-slug match, but
    # only when exactly one existing document has that title, so an
    # update-by-title can replace a file-ingested doc (Doc_<file> id,
    # human title) without ever nuking same-titled duplicates.
    @staticmethod
    def _existing_docs(col: Collection) -> dict[str, dict]:
        docs: dict[str, dict] = {}
        for chunk in col.chunks:
            entry = docs.setdefault(chunk.doc_id, {
                "id": chunk.doc_id,
                "title": chunk.metadata.get("title") or chunk.doc_id,
                "chunks": []})
            entry["chunks"].append(chunk)
        return docs

    @classmethod
    def _resolve_existing(cls, existing: dict[str, dict],
                          identity: str, title: str = "") -> Optional[str]:
        if identity in existing:
            return identity
        slug = _slug(title or identity)
        if not slug:
            return None
        matches = [doc_id for doc_id, e in existing.items()
                   if _slug(e["title"]) == slug]
        return matches[0] if len(matches) == 1 else None

    def _upsert_into(self, col: Collection, prepared: list) -> dict:
        """Apply an upsert; caller holds the registry lock.

        Matching is resolved against the pre-batch state only, so two
        new same-titled docs with distinct ids in one batch both land.
        If two batch docs resolve to the same existing document, the
        last one wins. Replaced documents keep their position; new
        documents append. Untouched Chunk objects are reused as-is.
        """
        existing = self._existing_docs(col)
        # target existing doc_id (or None for new) -> prepared entry
        final: dict[Optional[str], tuple] = {}
        order: list[Optional[str]] = []
        for identity, title, chunks in prepared:
            target = self._resolve_existing(existing, identity, title)
            key = target if target is not None else ("new", identity)
            if key not in final:
                order.append(key)
            final[key] = (target, identity, chunks)
        replacements = {t: chunks for t, _, chunks in final.values()
                        if t is not None}
        new_chunks: list[Chunk] = []
        emitted: set[str] = set()
        for chunk in col.chunks:
            if chunk.doc_id in replacements:
                if chunk.doc_id not in emitted:
                    new_chunks.extend(replacements[chunk.doc_id])
                    emitted.add(chunk.doc_id)
                continue
            new_chunks.append(chunk)
        added = 0
        for key in order:
            target, _, chunks = final[key]
            if target is None:
                new_chunks.extend(chunks)
                added += 1
        _check_chunk_cap(len(new_chunks), col.name)
        tombstone = [c for t in replacements for c in existing[t]["chunks"]]
        clear = [c for _, _, chunks in final.values() for c in chunks]
        col._replace_chunks(
            new_chunks,
            documents=len({c.doc_id for c in new_chunks}),
            tombstone=tombstone, clear_tombstones=clear)
        return {"collection": col.name, "added": added,
                "updated": len(replacements),
                "documents": col.documents, "chunks": len(col.chunks),
                "document_ids": [identity for _, identity, _
                                 in (final[k] for k in order)]}

    def _remove_from(self, col: Collection, identifiers: list[str]) -> dict:
        """Remove documents by id or title; caller holds the registry lock.

        All identifiers are resolved before anything is removed, so an
        unknown or ambiguous identifier leaves the collection unchanged.
        """
        if not identifiers:  # no-op, index untouched
            return {"collection": col.name, "removed": 0,
                    "removed_chunks": 0, "removed_ids": [],
                    "documents": col.documents, "chunks": len(col.chunks)}
        existing = self._existing_docs(col)
        targets: list[str] = []
        for identifier in identifiers:
            ident = str(identifier).strip()
            target = self._resolve_existing(existing, ident, ident)
            if target is None:
                slug = _slug(ident)
                ambiguous = [d for d, e in existing.items()
                             if _slug(e["title"]) == slug]
                if len(ambiguous) > 1:
                    raise ValueError(
                        f"ambiguous document title {identifier!r} in "
                        f"{col.name}: matches {sorted(ambiguous)}; "
                        "remove by document id")
                raise KeyError(
                    f"unknown document {identifier!r} in {col.name}")
            if target not in targets:
                targets.append(target)
        removed = [c for t in targets for c in existing[t]["chunks"]]
        kept = [c for c in col.chunks if c.doc_id not in set(targets)]
        col._replace_chunks(kept,
                            documents=len({c.doc_id for c in kept}),
                            tombstone=removed)
        return {"collection": col.name, "removed": len(targets),
                "removed_chunks": len(removed),
                "removed_ids": targets,
                "documents": col.documents, "chunks": len(col.chunks)}

    def _list_from(self, col: Collection) -> list[dict]:
        return [{"id": e["id"], "title": e["title"],
                 "chunks": len(e["chunks"])}
                for e in self._existing_docs(col).values()]

    def _named_for_mutation(self, name: str, create: bool) -> Collection:
        if name == DEFAULT or (name or "").startswith("session:"):
            raise ValueError(
                "the default corpus and session collections are not "
                "addressable by name here; use the *_session_* methods "
                "for session uploads")
        if not valid_name(name):
            raise ValueError("collection name must be 1-64 chars: letters, digits, - or _")
        col = self._named.get(name)
        if col is None:
            if not create:
                raise KeyError(f"unknown collection: {name}")
            col = Collection(name=name)
            self._named[name] = col
        return col

    def upsert_docs(self, name: str, docs: list[dict]) -> dict:
        """Add or replace documents in a named collection, live.

        A doc whose identity (doc_id/id, else title slug) matches an
        existing document replaces that document's chunks; otherwise it
        is added. The collection is created if it does not exist yet
        (same as ``add_docs``). Searchable immediately via the
        collection's BM25; no restart or source re-ingest. Returns
        counts: {collection, added, updated, documents, chunks,
        document_ids}.
        """
        prepared = _prepare_upserts(docs)  # validate before creating
        with self._lock:
            col = self._named_for_mutation(name, create=bool(prepared))
            if not prepared:  # empty batch: no-op, index untouched
                return {"collection": col.name, "added": 0, "updated": 0,
                        "documents": col.documents,
                        "chunks": len(col.chunks), "document_ids": []}
            return self._upsert_into(col, prepared)

    def remove_docs(self, name: str, doc_ids_or_titles: list[str]) -> dict:
        """Delete documents (by id or unambiguous title) from a named
        collection, live. KeyError for an unknown collection/document,
        ValueError for an ambiguous title; nothing is removed unless
        every identifier resolves. Returns removal counts."""
        with self._lock:
            return self._remove_from(
                self._named_for_mutation(name, create=False),
                doc_ids_or_titles)

    def list_documents(self, name: str) -> list[dict]:
        """[{id, title, chunks}] for a named collection, in document
        order. KeyError for an unknown collection."""
        with self._lock:
            return self._list_from(
                self._named_for_mutation(name, create=False))

    def upsert_session_docs(self, session_id: str, docs: list[dict]) -> dict:
        """``upsert_docs`` for a session's ephemeral upload collection.
        Creates (and selects) the session collection if none exists."""
        prepared = _prepare_upserts(docs)
        with self._lock:
            col = self._session_collections.get(session_id)
            if col is None:
                if not prepared:
                    raise KeyError("no uploaded documents in this session")
                col = Collection(name=f"session:{session_id[:8]}",
                                 ephemeral=True)
                self._session_collections[session_id] = col
                self._selection[session_id] = col.name
            if not prepared:
                return {"collection": col.name, "added": 0, "updated": 0,
                        "documents": col.documents,
                        "chunks": len(col.chunks), "document_ids": []}
            return self._upsert_into(col, prepared)

    def remove_session_docs(self, session_id: str,
                            doc_ids_or_titles: list[str]) -> dict:
        """``remove_docs`` for a session collection. KeyError when the
        session has no uploaded documents or the document is unknown."""
        with self._lock:
            col = self._session_collections.get(session_id)
            if col is None:
                raise KeyError("no uploaded documents in this session")
            return self._remove_from(col, doc_ids_or_titles)

    def list_session_documents(self, session_id: str) -> list[dict]:
        """``list_documents`` for a session collection."""
        with self._lock:
            col = self._session_collections.get(session_id)
            if col is None:
                raise KeyError("no uploaded documents in this session")
            return self._list_from(col)

    # ── session uploads / selection ──────────────────────────────────────
    def _store(self):
        if self._upload_store is None:
            from app.shared_state import get_session_upload_store
            self._upload_store = get_session_upload_store()
        return self._upload_store

    def _materialize_session(self, session_id: str):
        """Session collection from the shared store (another replica may
        have received the upload), cached locally. Caller holds lock."""
        col = self._session_collections.get(session_id)
        if col is not None:
            return col
        try:
            docs = self._store().load(session_id)
        except Exception:
            docs = None
        if not docs:
            return None
        col = Collection(name=f"session:{session_id[:8]}",
                         chunks=docs_to_chunks(docs),
                         documents=len(docs), ephemeral=True)
        self._session_collections[session_id] = col
        return col

    def set_session_docs(self, session_id: str, docs: list[dict], append: bool = False) -> Collection:
        # Persist to the shared store first (Redis when configured) so
        # any replica can serve this session's uploads; ValueError from
        # the store's size guard propagates to the route as 413.
        if append:
            merged = self._store().append(session_id, docs)
        else:
            self._store().save(session_id, docs)
            merged = docs
        chunks = docs_to_chunks(merged)
        try:
            _check_chunk_cap(len(chunks), "session upload")
        except ValueError:
            try:
                self._store().delete(session_id)
            except Exception:
                pass
            raise
        with self._lock:
            col = Collection(name=f"session:{session_id[:8]}",
                             chunks=chunks,
                             documents=len(merged), ephemeral=True)
            self._session_collections[session_id] = col
            self._selection[session_id] = col.name
            return col

    def clear_session(self, session_id: str) -> None:
        try:
            self._store().delete(session_id)
        except Exception:
            pass
        with self._lock:
            self._session_collections.pop(session_id, None)
            self._selection.pop(session_id, None)

    def select(self, session_id: str, name: str) -> str:
        if name == DEFAULT:
            with self._lock:
                self._selection.pop(session_id, None)
            return DEFAULT
        if name.startswith("session:"):
            with self._lock:
                col = self._materialize_session(session_id)
                if col is None:
                    raise ValueError("no uploaded documents in this session")
                self._selection[session_id] = col.name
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
            with self._lock:
                col = self._materialize_session(session_id)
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
