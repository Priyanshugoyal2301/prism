"""Failure-path tests: the engine must degrade, never crash."""

from __future__ import annotations

import asyncio
import json

import pytest

from app.gateway import _load_scenario
from app.retrieval.bm25 import BM25Index
from app.retrieval.dense import DenseIndex
from app.retrieval.fusion import HybridRetriever
from app.retrieval.index import CorpusLoader, IndexManager
from app.schemas import Chunk


def _chunk(cid="Doc_01 §1", text="workshop in Pune for thirty people"):
    return Chunk(chunk_id=cid, doc_id="Doc_01", section="§1", text=text,
                 token_count=len(text.split()))


# ── Corpus loading ────────────────────────────────────────────────────────────

def test_missing_corpus_dir_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        CorpusLoader(str(tmp_path / "nope")).load()


def test_corrupt_jsonl_lines_are_skipped(tmp_path):
    p = tmp_path / "corpus.jsonl"
    p.write_text(
        '{"doc_id": "Doc_01", "title": "T", "sections": '
        '[{"id": "§1", "heading": "H", "body": "hello world"}]}\n'
        "this is not json\n"
        '["not", "an", "object"]\n'
        '{"doc_id": "Doc_02", "title": "T2", "sections": '
        '[{"id": "§1", "heading": "H", "body": "second doc"}, "junk"]}\n',
        encoding="utf-8",
    )
    docs = CorpusLoader(str(tmp_path)).load()
    assert [d.doc_id for d in docs] == ["Doc_01", "Doc_02"]
    assert len(docs[1].sections) == 1  # junk section skipped


def test_corrupt_json_file_does_not_kill_loader(tmp_path):
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "good.json").write_text(json.dumps([{
        "doc_id": "Doc_01", "title": "T",
        "sections": [{"id": "§1", "heading": "H", "body": "hello"}],
    }]), encoding="utf-8")
    docs = CorpusLoader(str(tmp_path)).load()
    assert [d.doc_id for d in docs] == ["Doc_01"]


def test_empty_corpus_builds_unloaded_index(tmp_path):
    mgr = IndexManager()
    mgr.build(str(tmp_path))
    assert mgr.is_loaded is False
    assert mgr.chunks == []


def test_demo_corpus_loads_and_chunks():
    mgr = IndexManager()
    mgr.build("data/corpus")
    assert mgr.is_loaded
    assert len(mgr.chunks) >= 30


# ── Retrieval degradation ─────────────────────────────────────────────────────

def test_bm25_empty_index_returns_no_hits():
    idx = BM25Index()
    idx.build([])
    assert idx.query("anything") == []


def test_bm25_empty_query_returns_no_hits():
    idx = BM25Index()
    idx.build([_chunk()])
    assert idx.query("") == []
    assert idx.query("!!! ???") == []


def test_dense_unavailable_without_heavy_deps_or_empty_corpus():
    dense = DenseIndex()
    dense.build([])  # empty corpus: unavailable, no exception
    assert dense.available is False
    assert dense.query("workshop Pune") == []
    with pytest.raises(RuntimeError):
        dense.embed_query("workshop Pune")


def test_hybrid_retriever_survives_dense_failure():
    bm25 = BM25Index()
    bm25.build([_chunk(),
                _chunk("Doc_02 §1", "cancellation policy refund timeline"),
                _chunk("Doc_03 §1", "catering lunch buffet options"),
                _chunk("Doc_04 §1", "travel reimbursement hotel claim")])

    class ExplodingDense:
        def query(self, *a, **k):
            raise RuntimeError("faiss exploded")

    result = HybridRetriever().query(
        "s1", "sq1", "workshop Pune", bm25, ExplodingDense())
    assert result.hits  # BM25 hits still fused and returned


def test_session_cache_clear_actually_clears():
    bm25 = BM25Index()
    bm25.build([_chunk(),
                _chunk("Doc_02 §1", "cancellation policy refund timeline"),
                _chunk("Doc_03 §1", "catering lunch buffet options")])
    dense = DenseIndex()
    dense.build([])
    retriever = HybridRetriever()
    retriever.query("sess-a", "sq1", "workshop Pune", bm25, dense)
    assert retriever.cache_size == 1
    retriever.clear_session_cache("sess-a")
    assert retriever.cache_size == 0


# ── Input validation ──────────────────────────────────────────────────────────

def test_scenario_path_traversal_rejected():
    with pytest.raises(ValueError):
        _load_scenario("../../etc/passwd", "s1")


def test_missing_scenario_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        _load_scenario("scenario_does_not_exist", "s1")


# ── End-to-end rules-only replay over the demo corpus ────────────────────────

def test_replay_workshop_scenario_cites_demo_corpus():
    from app.gateway import run_replay
    from app.retrieval.index import get_index_manager
    from app.schemas import ReplayRequest

    get_index_manager().build("data/corpus")
    resp = asyncio.run(run_replay(ReplayRequest(
        scenario_name="scenario_01_workshop_pune", speed_multiplier=100)))
    assert resp.turn_record.answer
    assert resp.turn_record.citations
    assert all(c.startswith("Doc_") for c in resp.turn_record.citations)
