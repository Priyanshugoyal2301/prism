"""Corpus scale + pitch-demo invariants: big KB, scenarios still win,
frontend voice/CTA present, no hackathon branding."""

from __future__ import annotations

from pathlib import Path

from app.retrieval.index import IndexManager

ROOT = Path(__file__).resolve().parent.parent


def _manager() -> IndexManager:
    mgr = IndexManager()
    mgr.build(str(ROOT / "data" / "corpus"))
    return mgr


def test_corpus_is_pitch_scale():
    mgr = _manager()
    doc_ids = {c.doc_id for c in mgr.chunks}
    assert len(doc_ids) >= 200
    assert len(mgr.chunks) >= 600
    assert all(c.text.strip() for c in mgr.chunks)
    # Original scenario docs survive the expansion.
    assert {"Doc_01", "Doc_02", "Doc_03", "Doc_04", "Doc_05"} <= doc_ids


def test_scenario_queries_still_surface_original_docs():
    mgr = _manager()
    top = [r.chunk.doc_id for r in mgr.bm25.query(
        "workshop Pune cancellation catering", top_k=4)]
    assert {"Doc_01", "Doc_02", "Doc_03"} <= set(top)
    top = [r.chunk.doc_id for r in mgr.bm25.query(
        "international travel booking after travel", top_k=2)]
    assert top == ["Doc_05", "Doc_05"]


def test_new_domain_queries_hit_knowledge_base():
    mgr = _manager()
    hits = mgr.bm25.query("API rate limits requests per minute", top_k=3)
    assert hits and hits[0].chunk.doc_id.startswith("KB_SUP")
    hits = mgr.bm25.query("earned leave carry forward balance", top_k=3)
    assert hits and hits[0].chunk.doc_id.startswith("KB_HR")


def test_frontend_voice_cta_and_no_branding():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "samsung" not in html.lower()
    assert "Try <span" in html  # console is at the top now, no hero CTA
    assert "SpeechRecognition" in html
    assert "speechSynthesis" in html
    assert "Voice needs Chrome/Edge" in html
