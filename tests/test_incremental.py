"""Incremental add/update/delete of documents in live collections."""

from __future__ import annotations

import threading
import uuid

import pytest

from app.collections import CollectionRegistry, _ConsistentDense, document_id
from app.schemas import Chunk, RetrievalResult


def doc(term: str, doc_id: str | None = None, title: str | None = None) -> dict:
    d: dict = {"title": title or f"Doc {term}",
               "sections": [{"id": "§1", "heading": "Body",
                             "body": f"The unique marker is {term} here."}]}
    if doc_id is not None:
        d["doc_id"] = doc_id
    return d


def hits(col, term: str) -> list[str]:
    return [r.chunk.doc_id for r in col.bm25.query(term)]


@pytest.fixture()
def reg() -> CollectionRegistry:
    return CollectionRegistry()


def test_document_identity_precedence():
    assert document_id({"doc_id": "A", "id": "B", "title": "T"}) == "A"
    assert document_id({"id": "B", "title": "T"}) == "B"
    assert document_id({"title": "Leave Policy!"}) == "leave_policy"
    with pytest.raises(ValueError):
        document_id({"sections": []})
    with pytest.raises(ValueError):
        document_id({"title": "!!!"})


def test_add_searchable_immediately_and_list(reg):
    out = reg.upsert_docs("handbook", [doc("zorblax", "Doc_a"),
                                       doc("quivern", "Doc_b")])
    assert out == {"collection": "handbook", "added": 2, "updated": 0,
                   "documents": 2, "chunks": 2,
                   "document_ids": ["Doc_a", "Doc_b"]}
    col = reg.get_named("handbook")
    assert hits(col, "zorblax") == ["Doc_a"]
    assert hits(col, "quivern") == ["Doc_b"]
    assert reg.list_documents("handbook") == [
        {"id": "Doc_a", "title": "Doc zorblax", "chunks": 1},
        {"id": "Doc_b", "title": "Doc quivern", "chunks": 1}]
    # Adding to the now-existing collection appends, still live.
    out = reg.upsert_docs("handbook", [doc("wobblefox", "Doc_c")])
    assert (out["added"], out["updated"], out["documents"]) == (1, 0, 3)
    assert hits(col, "wobblefox") == ["Doc_c"]


def test_update_by_id_replaces_content_keeps_other_chunks(reg):
    reg.upsert_docs("c", [doc("zorblax", "Doc_a"), doc("quivern", "Doc_b")])
    col = reg.get_named("c")
    untouched = [c for c in col.chunks if c.doc_id == "Doc_b"]
    assert hits(col, "zorblax") == ["Doc_a"]  # build BM25 before mutation

    out = reg.upsert_docs("c", [doc("newtermx", "Doc_a", title="Doc renamed")])
    assert (out["added"], out["updated"], out["documents"]) == (0, 1, 2)
    assert hits(col, "zorblax") == []          # old unique term gone
    assert hits(col, "newtermx") == ["Doc_a"]  # new term found
    assert hits(col, "quivern") == ["Doc_b"]
    # Untouched document: same Chunk objects, same ids, same position.
    assert [c for c in col.chunks if c.doc_id == "Doc_b"] == untouched
    assert all(a is b for a, b in
               zip([c for c in col.chunks if c.doc_id == "Doc_b"], untouched))
    assert [d["id"] for d in reg.list_documents("c")] == ["Doc_a", "Doc_b"]


def test_update_by_title_matches_ingested_doc(reg):
    # File-ingested shape: Doc_<file> id, human title, no id on update.
    reg.create("c", [doc("zorblax", "Doc_leave_policy", title="Leave Policy"),
                     doc("quivern", "Doc_b")])
    out = reg.upsert_docs("c", [doc("newtermx", title="Leave Policy")])
    assert (out["added"], out["updated"]) == (0, 1)
    col = reg.get_named("c")
    assert hits(col, "zorblax") == []
    assert hits(col, "newtermx") == ["leave_policy"]
    # Title-only identity for a brand-new document is its slug.
    reg.upsert_docs("c", [doc("wobblefox", title="Travel Guide")])
    assert "travel_guide" in [d["id"] for d in reg.list_documents("c")]


def test_delete_by_id_and_title(reg):
    reg.upsert_docs("c", [doc("zorblax", "Doc_a", title="Alpha"),
                          doc("quivern", "Doc_b", title="Beta"),
                          doc("wobblefox", "Doc_c", title="Gamma")])
    col = reg.get_named("c")
    out = reg.remove_docs("c", ["Doc_a"])
    assert out["removed"] == 1 and out["removed_chunks"] == 1
    assert out["documents"] == 2
    assert hits(col, "zorblax") == []       # unique term unsearchable
    assert hits(col, "quivern") == ["Doc_b"]
    out = reg.remove_docs("c", ["Beta", "Doc_c", "Doc_c"])  # title + dup id
    assert out["removed"] == 2 and out["documents"] == 0
    assert reg.list_documents("c") == []
    assert hits(col, "wobblefox") == []


def test_isolation_between_collections(reg):
    reg.upsert_docs("one", [doc("zorblax", "Doc_a")])
    reg.upsert_docs("two", [doc("zorblax", "Doc_a"), doc("quivern", "Doc_b")])
    one, two = reg.get_named("one"), reg.get_named("two")
    two_bm25, two_chunks = two.bm25, list(two.chunks)
    reg.remove_docs("one", ["Doc_a"])
    reg.upsert_docs("one", [doc("newtermx", "Doc_z")])
    assert hits(one, "zorblax") == []
    assert hits(two, "zorblax") == ["Doc_a"]     # other collection intact
    assert two.bm25 is two_bm25                  # its index never rebuilt
    assert two.chunks == two_chunks
    assert all(a is b for a, b in zip(two.chunks, two_chunks))


def test_session_collection_mutation(reg):
    sid, other = str(uuid.uuid4()), str(uuid.uuid4())
    reg.set_session_docs(sid, [doc("zorblax", "Doc_a", title="Alpha")])
    reg.set_session_docs(other, [doc("zorblax", "Doc_a", title="Alpha")])

    out = reg.upsert_session_docs(sid, [doc("quivern", "Doc_b"),
                                        doc("newtermx", "Doc_a", title="Alpha")])
    assert (out["added"], out["updated"], out["documents"]) == (1, 1, 2)
    col = reg.index_for_session(sid)
    assert hits(col, "zorblax") == []
    assert hits(col, "newtermx") == ["Doc_a"]
    assert hits(col, "quivern") == ["Doc_b"]
    # The other session's upload is untouched.
    assert hits(reg.index_for_session(other), "zorblax") == ["Doc_a"]

    assert [d["id"] for d in reg.list_session_documents(sid)] == ["Doc_a", "Doc_b"]
    out = reg.remove_session_docs(sid, ["Alpha"])
    assert out["removed"] == 1
    assert hits(col, "newtermx") == []
    assert reg.selected_name(sid) == col.name  # selection preserved


def test_session_upsert_creates_and_selects(reg):
    sid = str(uuid.uuid4())
    out = reg.upsert_session_docs(sid, [doc("zorblax", "Doc_a")])
    assert out["added"] == 1 and out["collection"].startswith("session:")
    assert hits(reg.index_for_session(sid), "zorblax") == ["Doc_a"]


def test_unknown_collection_and_document_errors(reg):
    with pytest.raises(KeyError):
        reg.list_documents("nope")
    with pytest.raises(KeyError):
        reg.remove_docs("nope", ["Doc_a"])
    with pytest.raises(KeyError):
        reg.list_session_documents(str(uuid.uuid4()))
    with pytest.raises(KeyError):
        reg.remove_session_docs(str(uuid.uuid4()), ["Doc_a"])
    with pytest.raises(ValueError):
        reg.upsert_docs("default", [doc("zorblax", "Doc_a")])
    with pytest.raises(ValueError):
        reg.upsert_docs("session:abc123", [doc("zorblax", "Doc_a")])
    with pytest.raises(ValueError):
        reg.upsert_docs("../evil", [doc("zorblax", "Doc_a")])

    reg.upsert_docs("c", [doc("zorblax", "Doc_a")])
    with pytest.raises(KeyError):
        reg.remove_docs("c", ["Doc_missing"])
    # Atomic: a valid id alongside an unknown one removes nothing.
    with pytest.raises(KeyError):
        reg.remove_docs("c", ["Doc_a", "Doc_missing"])
    assert hits(reg.get_named("c"), "zorblax") == ["Doc_a"]


def test_ambiguous_title_and_invalid_docs_are_atomic(reg):
    reg.upsert_docs("c", [doc("zorblax", "Doc_a", title="Same Title"),
                          doc("quivern", "Doc_b", title="Same Title")])
    with pytest.raises(ValueError, match="ambiguous"):
        reg.remove_docs("c", ["Same Title"])
    assert len(reg.list_documents("c")) == 2
    # Removing by id still works for same-titled docs.
    assert reg.remove_docs("c", ["Doc_a"])["removed"] == 1

    with pytest.raises(ValueError):  # no identity
        reg.upsert_docs("c", [{"sections": [{"body": "zorblax"}]}])
    with pytest.raises(ValueError):  # no readable content
        reg.upsert_docs("c", [doc("x", "Doc_empty") | {"sections": []}])
    # A bad doc in a batch prevents the good one from landing.
    with pytest.raises(ValueError):
        reg.upsert_docs("c", [doc("wobblefox", "Doc_new"),
                              {"title": "Empty", "sections": []}])
    assert "Doc_new" not in [d["id"] for d in reg.list_documents("c")]


def test_batch_last_wins_and_same_title_distinct_ids(reg):
    out = reg.upsert_docs("c", [doc("zorblax", "Doc_a"),
                                doc("newtermx", "Doc_a")])
    assert (out["added"], out["documents"]) == (1, 1)
    col = reg.get_named("c")
    assert hits(col, "zorblax") == []
    assert hits(col, "newtermx") == ["Doc_a"]

    out = reg.upsert_docs("d", [doc("zorblax", "Doc_a", title="Same"),
                                doc("quivern", "Doc_b", title="Same")])
    assert out["added"] == 2 and out["documents"] == 2


def test_dense_handle_filters_removed_and_replaced_chunks(reg):
    reg.upsert_docs("c", [doc("zorblax", "Doc_a"), doc("quivern", "Doc_b")])
    col = reg.get_named("c")
    stale = [RetrievalResult(chunk=c, dense_score=0.9) for c in col.chunks]

    class FakeDense:
        available = True

        def query(self, text, top_k=20):
            return list(stale)

        def embed_query(self, text):
            return [0.0]

    dense = _ConsistentDense(FakeDense(), col)
    assert len(dense.query("zorblax")) == 2
    reg.upsert_docs("c", [doc("newtermx", "Doc_a")])  # replaces Doc_a chunk
    reg.remove_docs("c", ["Doc_b"])
    assert dense.query("zorblax") == []  # neither stale chunk surfaces
    assert dense.available is True and dense.embed_query("x") == [0.0]


def test_concurrent_upserts_and_queries(reg):
    reg.upsert_docs("c", [doc("zorblax", "Doc_seed")])
    col = reg.get_named("c")
    errors: list[Exception] = []

    def worker(n: int) -> None:
        try:
            for i in range(10):
                reg.upsert_docs("c", [doc(f"term{n}x{i}", f"Doc_{n}_{i}")])
                col.bm25.query("zorblax")
        except Exception as e:  # pragma: no cover - failure path
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(reg.list_documents("c")) == 41
    assert hits(col, "term2x7") == ["Doc_2_7"]
