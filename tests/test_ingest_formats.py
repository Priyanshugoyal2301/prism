"""Notion / Confluence / generic-zip ingest, zip safety, OCR hook."""
import io
import shutil
import stat
import zipfile

import pytest

from app import ingest_formats
from app.ingest_formats import (
    OCRUnavailableError,
    detect_and_ingest,
    ingest_confluence_export,
    ingest_notion_export,
    looks_like_scanned_pdf,
    ocr_image,
    ocr_pdf,
)

NOTION_ID = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"


def make_zip(files: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def notion_zip() -> bytes:
    return make_zip({
        f"Home {NOTION_ID}.md": (
            "# Home\n\nWelcome to the workspace.\n\n"
            "## Rules\n\nThe library opens at nine every morning.\n"
        ),
        f"Projects/Alpha {NOTION_ID}.md": "# Alpha\n\nAlpha ships in June.\n",
        # Same title in another folder: duplicate titles must both survive.
        f"Archive/Alpha {NOTION_ID}.md": "# Alpha\n\nOld alpha notes from March.\n",
        f"Team Roster {NOTION_ID}.csv": (
            "Name,Role,Status\nAda,Engineer,Done\nGrace,Designer,In progress\n"
        ),
        f"Empty {NOTION_ID}.md": "   \n",
        "photo.png": b"\x89PNG not a page",
    })


def confluence_zip() -> bytes:
    page = """<html><head><title>Deploy Guide - Engineering - Confluence</title>
    <style>.x { color: red; }</style><script>track()</script></head>
    <body>
    <nav class="aui-nav">Home Spaces People</nav>
    <div class="breadcrumb">Engineering / Guides</div>
    <div id="main-content" class="wiki-content">
      <h1>Deploy Guide</h1>
      <p>Deploy on Fridays only after the freeze lifts.</p>
      <h2>Rollback</h2>
      <p>Rollback takes ten minutes with the blue button.</p>
    </div>
    <footer>Powered by Confluence</footer>
    </body></html>"""
    return make_zip({
        "index.html": "<html><body><h1>Space contents</h1>"
                      "<p>Deploy Guide</p></body></html>",
        "Deploy_Guide_123.html": page,
        "attachments/notes.txt": "Attachment note about the staging server.",
    })


def test_notion_export_pages_csv_and_duplicates():
    docs = ingest_notion_export(notion_zip())
    titles = [d["title"] for d in docs]
    assert titles.count("Alpha") == 2
    assert "Home" in titles and "Team Roster" in titles
    # Unique doc_ids, id-hash stripped, empty page and image skipped.
    ids = [d["doc_id"] for d in docs]
    assert len(ids) == len(set(ids)) == 4
    assert "Doc_home" in ids and "Doc_team_roster" in ids
    assert all(NOTION_ID not in i for i in ids)
    home = next(d for d in docs if d["title"] == "Home")
    assert "Rules" in [s["heading"] for s in home["sections"]]
    assert home["metadata"]["source_format"] == "notion"
    assert home["sections"][0]["id"] == "§1"
    roster = next(d for d in docs if d["title"] == "Team Roster")
    body = " ".join(s["body"] for s in roster["sections"])
    assert "Name: Ada" in body and "Role: Engineer" in body
    assert "Name: Grace" in body and "Status: In progress" in body


def test_confluence_export_strips_chrome_and_index():
    docs = ingest_confluence_export(confluence_zip())
    titles = [d["title"] for d in docs]
    assert "Deploy Guide" in titles
    assert "Space contents" not in titles  # index.html is the TOC
    guide = next(d for d in docs if d["title"] == "Deploy Guide")
    body = " ".join(s["body"] for s in guide["sections"])
    assert "freeze lifts" in body and "blue button" in body
    assert "Rollback" in [s["heading"] for s in guide["sections"]]
    for chrome in ("track()", "color: red", "Home Spaces People",
                   "Powered by Confluence", "Engineering / Guides"):
        assert chrome not in body
    assert any("staging server" in s["body"]
               for d in docs for s in d["sections"])


def test_confluence_entities_xml_only():
    entities = """<?xml version="1.0" encoding="UTF-8"?>
    <hibernate-generic>
      <object class="Page"><id>10</id>
        <property name="title">Onboarding</property>
        <property name="bodyContents"><collection>
          <element class="BodyContent">20</element>
        </collection></property>
      </object>
      <object class="BodyContent"><id>20</id>
        <property name="body"><![CDATA[<p>Collect your laptop on day one.</p>
        <h2>Buddy</h2><p>Your buddy meets you at reception.</p>]]></property>
      </object>
    </hibernate-generic>"""
    docs = ingest_confluence_export(make_zip({"entities.xml": entities}))
    assert [d["title"] for d in docs] == ["Onboarding"]
    body = " ".join(s["body"] for s in docs[0]["sections"])
    assert "laptop on day one" in body and "reception" in body


def test_zip_traversal_and_symlink_entries_skipped():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.md", "# Evil\n\nTraversal payload text.")
        zf.writestr("/abs.md", "# Abs\n\nAbsolute payload text.")
        link = zipfile.ZipInfo("link.md")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(link, "/etc/passwd")
        zf.writestr("good.md", "# Good\n\nPerfectly ordinary page text.")
    docs = detect_and_ingest("bundle.zip", buf.getvalue())
    assert [d["title"] for d in docs] == ["Good"]
    bodies = " ".join(s["body"] for d in docs for s in d["sections"])
    assert "payload" not in bodies and "passwd" not in bodies


def test_zip_guards_entry_count_size_and_ratio(monkeypatch):
    many = make_zip({f"f{i}.md": f"# Page {i}\n\nText {i}." for i in range(5)})
    monkeypatch.setattr(ingest_formats, "MAX_ZIP_ENTRIES", 3)
    with pytest.raises(ValueError, match="entries exceeds"):
        detect_and_ingest("many.zip", many)
    monkeypatch.undo()

    big = make_zip({"big.md": "# Big\n\n" + "word " * 5000})
    monkeypatch.setattr(ingest_formats, "MAX_ZIP_FILE_BYTES", 1024)
    with pytest.raises(ValueError, match="per-file limit"):
        detect_and_ingest("big.zip", big)
    monkeypatch.undo()

    monkeypatch.setattr(ingest_formats, "MAX_ZIP_TOTAL_BYTES", 1024)
    with pytest.raises(ValueError, match="total uncompressed limit"):
        detect_and_ingest("big.zip", big)
    monkeypatch.undo()

    # 2 MB of zeros: tiny compressed, ratio far past the sanity limit.
    bomb = make_zip({"bomb.txt": b"\x00" * (2 * 1024 * 1024)})
    with pytest.raises(ValueError, match="compression ratio"):
        detect_and_ingest("bomb.zip", bomb)

    with pytest.raises(ValueError, match="not a valid zip"):
        detect_and_ingest("fake.zip", b"this is not a zip")


@pytest.mark.skipif(bool(shutil.which("tesseract")),
                    reason="tesseract installed; unavailable-path not applicable")
def test_ocr_unavailable_error_is_clear():
    with pytest.raises(OCRUnavailableError, match="tesseract"):
        ocr_image(b"\x89PNG fake", "scan.png")
    with pytest.raises(OCRUnavailableError, match="apt install tesseract-ocr"):
        ocr_pdf(b"%PDF-1.4 fake", "scan.pdf")
    with pytest.raises(OCRUnavailableError, match="tesseract"):
        detect_and_ingest("scan.png", b"\x89PNG fake")


def test_scanned_pdf_detection_unknown_without_parser():
    # Not a PDF at all (and pypdf may be absent): honest "unknown".
    assert looks_like_scanned_pdf(b"not a pdf") is None


def test_dispatcher_routing():
    notion = detect_and_ingest("Export.zip", notion_zip())
    assert {d["metadata"]["source_format"] for d in notion} == {"notion"}

    confluence = detect_and_ingest("space.zip", confluence_zip())
    assert {d["metadata"]["source_format"] for d in confluence} == {"confluence"}

    generic = detect_and_ingest("docs.zip", make_zip({
        "a.txt": "Plain text about quarterly planning.",
        "sub/b.md": "# Beta\n\nBeta notes live here.",
        "skip.exe": b"MZ binary",
    }))
    assert [d["title"] for d in generic] == ["A", "Beta"]

    single_csv = detect_and_ingest("prices.csv", b"Item,Price\nPen,10\nBook,250\n")
    assert len(single_csv) == 1
    assert "Item: Book" in single_csv[0]["sections"][0]["body"]

    single_md = detect_and_ingest("note.md", b"# Note\n\nRemember the milk run.")
    assert single_md[0]["title"] == "Note"

    assert detect_and_ingest("empty.txt", b"   ") == []
    with pytest.raises(ValueError, match="unsupported type"):
        detect_and_ingest("setup.exe", b"MZ")
