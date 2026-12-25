"""Hosted-playground sample corpora: registry, loader, and retrieval.

The two file-backed samples (research papers, legal policies) must load
in the exact corpus doc shape, stay clearly labelled synthetic, and
answer known-fact questions through the same BM25 + docs_to_chunks path
the collections machinery uses. The company handbook is the built-in
default corpus, so its loader result is the None marker.
"""
from __future__ import annotations

import pytest

from app.collections import docs_to_chunks
from app.retrieval.bm25 import BM25Index
from app.samples import (
    SAMPLE_CORPORA,
    SAMPLE_IDS,
    get_sample,
    is_valid_sample_id,
    list_samples,
    load_sample_docs,
)

FILE_SAMPLES = ["research-papers", "legal-policies"]


def test_registry_has_three_unique_synthetic_samples():
    assert SAMPLE_IDS == ("company-handbook", "research-papers", "legal-policies")
    assert len(set(SAMPLE_IDS)) == len(SAMPLE_IDS) == 3
    for entry in SAMPLE_CORPORA:
        assert entry["label"].strip()
        assert entry["description"].strip()
        assert entry["synthetic"] is True
        assert entry["path"]
        assert entry["example_questions"]
    # Exactly one built-in (the default corpus); the rest are files.
    assert [s["id"] for s in SAMPLE_CORPORA if s["builtin"]] == ["company-handbook"]


def test_list_samples_returns_mutation_safe_copies():
    listed = list_samples()
    assert [s["id"] for s in listed] == list(SAMPLE_IDS)
    listed[0]["label"] = "mutated"
    listed[0]["example_questions"].append("mutated?")
    assert list_samples()[0]["label"] != "mutated"
    assert "mutated?" not in list_samples()[0]["example_questions"]


def test_unknown_sample_id_is_rejected():
    assert is_valid_sample_id("research-papers")
    assert not is_valid_sample_id("nope")
    assert not is_valid_sample_id("")
    with pytest.raises(ValueError, match="unknown sample corpus"):
        load_sample_docs("nope")
    with pytest.raises(ValueError, match="unknown sample corpus"):
        get_sample("../etc/passwd")


def test_company_handbook_is_builtin_marker():
    # Already indexed as the default corpus at startup: nothing to load.
    assert load_sample_docs("company-handbook") is None


@pytest.mark.parametrize("sample_id", FILE_SAMPLES)
def test_sample_corpus_shape_and_counts(sample_id):
    docs = load_sample_docs(sample_id)
    assert 24 <= len(docs) <= 36
    doc_ids = [d["doc_id"] for d in docs]
    assert len(set(doc_ids)) == len(doc_ids)
    for doc in docs:
        assert doc["title"].strip()
        assert doc["metadata"]["synthetic"] is True
        assert doc["metadata"]["sample"] == sample_id
        assert len(doc["sections"]) >= 2
        for section in doc["sections"]:
            assert section["id"].strip()
            assert section["heading"].strip()
            assert len(section["body"].split()) >= 20
        # Clearly synthetic in the content itself, not just the picker.
        assert "Synthetic sample" in doc["sections"][0]["body"]
    chunks = docs_to_chunks(docs)
    assert 48 <= len(chunks) <= 144
    assert all(c.text.strip() for c in chunks)
    assert {c.doc_id for c in chunks} == set(doc_ids)


def _top_hit(sample_id: str, query: str):
    index = BM25Index()
    index.build(docs_to_chunks(load_sample_docs(sample_id)))
    hits = index.query(query, top_k=3)
    assert hits, f"no BM25 hits for {query!r} in {sample_id}"
    return hits[0].chunk


def test_research_papers_answer_known_facts():
    chunk = _top_hit("research-papers", "What nDCG did LatticeRank report?")
    assert chunk.doc_id == "RP_01"
    assert "0.648" in chunk.text

    chunk = _top_hit(
        "research-papers",
        "What chunk size worked best for document question answering?")
    assert chunk.doc_id == "RP_02"
    assert "256 tokens" in chunk.text

    chunk = _top_hit(
        "research-papers",
        "How much did active learning reduce the labelling budget?")
    assert chunk.doc_id == "RP_29"


def test_legal_policies_answer_known_facts():
    chunk = _top_hit(
        "legal-policies",
        "How many days do I have to get a full refund on an annual subscription?")
    assert chunk.doc_id == "LP_01"
    assert "30 days" in chunk.text

    chunk = _top_hit(
        "legal-policies",
        "Within how many days must a security deposit be returned?")
    assert chunk.doc_id == "LP_05"
    assert "21" in chunk.text  # returned within 21 days / by the 21-day deadline

    chunk = _top_hit(
        "legal-policies",
        "How long is the probation period and what notice applies?")
    assert chunk.doc_id == "LP_08"
