"""Hindi/Hinglish query expansion + OCR availability behaviour."""
from __future__ import annotations

import shutil

import pytest

from app.query_lang import expand_query, looks_hindi


def test_hinglish_expands_to_english_terms():
    assert "leave" in expand_query("meri chhutti kitni hai")
    assert "salary" in expand_query("tankhwah kab milegi")


def test_devanagari_expands():
    assert "leave" in expand_query("मेरी छुट्टी कितनी है")
    assert looks_hindi("मेरी छुट्टी कितनी है")


def test_english_query_unchanged():
    q = "earned leave carry forward cap"
    assert expand_query(q) == q
    assert not looks_hindi(q)


def test_hindi_query_retrieves_english_doc():
    from app.retrieval.index import IndexManager
    mgr = IndexManager()
    mgr.build("data/corpus")
    hits = mgr.bm25.query("tankhwah kab milegi", top_k=3)
    assert hits and hits[0].chunk.doc_id == "KB_HR_005"


@pytest.mark.skipif(not shutil.which("tesseract"),
                    reason="tesseract not installed")
def test_ocr_image_roundtrip():
    import io
    from PIL import Image, ImageDraw
    from app.ingest_formats import detect_and_ingest, ocr_image
    img = Image.new("RGB", (1200, 300), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 100), "Dinner token counter opens at seven", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    text = ocr_image(buf.getvalue(), "note.png")
    assert "Dinner" in text and "token" in text
    docs = detect_and_ingest("note.png", buf.getvalue())
    assert docs and "Dinner" in docs[0]["sections"][0]["body"]
