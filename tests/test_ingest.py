"""Own-documents ingestion: chunking, txt/md parsing, corpus round-trip."""
import json

import pytest

from app.ingest import chunk_text, ingest_path, main
from app.retrieval.index import CorpusLoader


def test_chunk_text_overlap_and_budget():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_text(text, chunk_words=30, overlap_words=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 30 for c in chunks)
    # Overlap: the tail of chunk 1 reappears at the head of chunk 2.
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert chunk_text("   ") == []
    assert chunk_text("one two three") == ["one two three"]


def test_ingest_txt_and_md(tmp_path):
    (tmp_path / "notes.txt").write_text(
        "The library opens at nine. Members can borrow five books.", encoding="utf-8")
    (tmp_path / "guide.md").write_text(
        "# Bakery Guide\n\n## Hours\n\nWe open at seven every morning.\n\n"
        "## Cakes\n\nCustom cakes need forty-eight hours of notice.\n",
        encoding="utf-8")
    (tmp_path / "ignore.png").write_bytes(b"\x89PNG")
    docs = ingest_path(tmp_path)
    assert [d["doc_id"] for d in docs] == ["Doc_guide", "Doc_notes"]
    guide = docs[0]
    assert guide["title"] == "Bakery Guide"
    headings = [s["heading"] for s in guide["sections"]]
    assert "Hours" in headings and "Cakes" in headings
    assert all(s["id"].startswith("§") for s in guide["sections"])


def test_ingest_cli_writes_loadable_corpus(tmp_path):
    src = tmp_path / "docs"
    src.mkdir()
    (src / "a.md").write_text("# Alpha\n\n## Fees\n\nThe fee is six hundred rupees a year.",
                              encoding="utf-8")
    out = tmp_path / "custom_corpus.json"
    assert main([str(src), "--out", str(out)]) == 0
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw[0]["doc_id"] == "Doc_a"
    # The server loader accepts the file path directly (CORPUS_PATH=<file>).
    loaded = CorpusLoader(str(out)).load()
    assert len(loaded) == 1
    assert "six hundred" in loaded[0].sections[0].body


def test_ingest_missing_and_empty(tmp_path):
    assert main([str(tmp_path / "nope")]) == 1
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main([str(empty), "--out", str(tmp_path / "x.json")]) == 1


def test_pdf_without_pypdf_gives_clear_message(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "pypdf":
            raise ImportError("no pypdf")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.4 fake")
    with pytest.raises(RuntimeError, match="pip install pypdf"):
        ingest_path(tmp_path)
