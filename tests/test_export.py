"""Answer export: Markdown + hand-rolled PDF (app/export.py).

The sample mirrors the real AskResponse dict shape from app/schemas.py:
``answer`` text with "[chunk_id]" markers, ``claims[].text`` with nested
``citations[{chunk_id, doc_id, section, support_score, verified}]``, and
the flat top-level ``citations`` list of chunk_ids.
"""

from __future__ import annotations

import re

import pytest

from app.export import answer_to_markdown, answer_to_pdf

SAMPLE = {
    "session_id": "00000000-0000-4000-8000-000000000000",
    "question": "What is the cancellation policy for a workshop in Pune?",
    "answer": (
        "Workshops can be cancelled up to 7 days ahead for a full refund. "
        "[KB_HR_001 §2]\n\nCatering is booked separately. [Doc_02 §1]"
    ),
    "claims": [
        {
            "claim_id": "a1b2c3d4",
            "text": "Workshops can be cancelled up to 7 days ahead "
                    "for a full refund.",
            "sub_query_id": "sq1",
            "citations": [
                {
                    "chunk_id": "KB_HR_001 §2",
                    "doc_id": "KB_HR_001",
                    "section": "2",
                    "support_score": 0.82,
                    "verified": True,
                    # Optional enrichment a caller may attach.
                    "title": "Workshop policy",
                    "text": "Cancellations made at least seven days before "
                            "the workshop receive a full refund.",
                }
            ],
            "is_uncertain": False,
        },
        {
            "claim_id": "e5f6a7b8",
            "text": "Catering is booked separately.",
            "sub_query_id": "sq2",
            "citations": [
                {
                    "chunk_id": "Doc_02 §1",
                    "doc_id": "Doc_02",
                    "section": "1",
                    "support_score": 0.76,
                    "verified": True,
                }
            ],
            "is_uncertain": False,
        },
    ],
    "citations": ["KB_HR_001 §2", "Doc_02 §1"],
    "uncertainty": "",
    "answer_version": 1,
}


def _page_count(pdf: bytes) -> int:
    return len(re.findall(rb"/Type /Page(?![a-z])", pdf))


def _assert_valid_xref(pdf: bytes) -> None:
    """Every xref offset must point at its object; startxref at the table."""
    match = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", pdf)
    assert match, "missing startxref / %%EOF trailer"
    xref_at = int(match.group(1))
    assert pdf[xref_at:xref_at + 4] == b"xref"

    header = re.match(rb"xref\s+0\s+(\d+)\s+", pdf[xref_at:])
    assert header, "malformed xref header"
    count = int(header.group(1))
    entries_at = xref_at + header.end()
    for object_id in range(count):
        entry = pdf[entries_at + 20 * object_id:
                    entries_at + 20 * (object_id + 1)]
        assert re.fullmatch(rb"\d{10} \d{5} [nf] \n", entry), entry
        if object_id == 0:
            continue
        offset = int(entry[:10])
        assert pdf[offset:].startswith(f"{object_id} 0 obj".encode()), (
            object_id, offset)
    assert f"/Count {_page_count(pdf)}".encode() in pdf


# ─────────────────────────────────────────────────────────────────────────────
# Markdown
# ─────────────────────────────────────────────────────────────────────────────

def test_markdown_contains_question_answer_claims_and_sources():
    md = answer_to_markdown(SAMPLE)
    assert md.startswith("# prism answer")
    assert "## Question" in md
    assert "What is the cancellation policy for a workshop in Pune?" in md
    assert "## Answer" in md
    assert "Workshops can be cancelled up to 7 days ahead" in md
    assert "[KB_HR_001 §2]" in md  # original citation marker preserved
    assert "## Claims" in md
    assert "- Workshops can be cancelled up to 7 days ahead" in md
    assert "[1]" in md and "[2]" in md  # numbered claim markers
    assert "## Sources" in md
    # Plain-language label + section, with the raw chunk_id alongside.
    assert "Workshop policy · Section 2" in md
    assert "(`KB_HR_001 §2`)" in md
    assert "Doc 2 · Section 1" in md
    assert "(`Doc_02 §1`)" in md
    # Chunk excerpt is quoted when the caller supplied one.
    assert "> Cancellations made at least seven days" in md
    assert md.rstrip().endswith("Exported from prism")


def test_markdown_question_argument_overrides_payload():
    md = answer_to_markdown(SAMPLE, question="A different question?")
    assert "A different question?" in md
    assert "cancellation policy for a workshop in Pune" not in md


def test_markdown_escapes_structure_injection():
    hostile = {
        "question": "# Not a heading\n[click me](https://example.invalid) "
                    "and <script>alert(1)</script>",
        "answer": "*emphasis* and `code` and _under_ stay literal.\n"
                  "- not a list item\n1. not a numbered item",
        "claims": [{"text": "A | table | breaker", "citations": []}],
        "citations": [],
    }
    md = answer_to_markdown(hostile)
    assert "\\# Not a heading" in md
    assert "\\[click me\\](https://example.invalid)" in md
    assert "\\<script>" in md
    assert "\\*emphasis\\*" in md
    assert "\\`code\\`" in md
    assert "\\_under\\_" in md
    assert "\\- not a list item" in md
    assert "1\\. not a numbered item" in md
    assert "A \\| table \\| breaker" in md
    assert "No sources were cited." in md


def test_markdown_tolerates_missing_and_minimal_fields():
    empty = answer_to_markdown({})
    assert "# prism answer" in empty
    assert "No answer text was provided." in empty
    assert "No sources were cited." in empty
    assert "Exported from prism" in empty

    answer_only = answer_to_markdown({"answer": "Only this."})
    assert "Only this." in answer_only
    assert "## Question" not in answer_only
    assert "## Claims" not in answer_only

    # Flat string citations and string claim citations both work, and a
    # repeated citation is listed once in Sources.
    flat = answer_to_markdown({
        "answer": "See the policy.",
        "claims": [{"text": "See the policy.",
                    "citations": ["KB_FIN_003 §4.1"]}],
        "citations": ["KB_FIN_003 §4.1"],
    })
    assert flat.count("Finance doc 3 · Section 4.1") == 1
    assert "(`KB_FIN_003 §4.1`)" in flat


def test_markdown_preserves_unicode_and_marks_uncertainty():
    md = answer_to_markdown({
        "question": "दिल्ली में कार्यालय कहाँ है?",
        "answer": "The café costs ₹500 — see §2.",
        "claims": [{"text": "The café costs ₹500.",
                    "is_uncertain": True, "citations": []}],
        "uncertainty": "Prices may have changed.",
    })
    assert "दिल्ली" in md
    assert "₹500" in md
    assert "*(uncertain)*" in md
    assert "## Uncertainty" in md
    assert "Prices may have changed." in md


def test_export_rejects_non_dict_answer():
    with pytest.raises(TypeError):
        answer_to_markdown("not a dict")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        answer_to_pdf(42)  # type: ignore[arg-type]


# ─────────────────────────────────────────────────────────────────────────────
# PDF
# ─────────────────────────────────────────────────────────────────────────────

def test_pdf_is_well_formed_and_contains_answer_and_citations():
    pdf = answer_to_pdf(SAMPLE)
    assert pdf.startswith(b"%PDF-1.4")
    assert pdf.rstrip().endswith(b"%%EOF")
    _assert_valid_xref(pdf)
    assert _page_count(pdf) == 1
    # Content streams are uncompressed, so text is directly extractable.
    assert b"prism answer" in pdf
    assert b"What is the cancellation policy" in pdf
    assert b"Workshops can be cancelled up to 7 days ahead" in pdf
    assert b"Sources" in pdf
    assert b"Workshop policy" in pdf
    assert b"Section 2" in pdf
    assert b"KB_HR_001" in pdf
    assert b"Doc_02" in pdf
    assert b"Cancellations made at least seven days" in pdf
    assert b"Exported from prism" in pdf
    assert b"Page 1 of 1" in pdf
    assert b"/BaseFont /Helvetica" in pdf


def test_pdf_long_answer_paginates():
    paragraph = ("The workshop policy covers booking, cancellation, "
                 "catering and room layout in some detail. ")
    long_answer = {
        "question": "Tell me everything about workshops.",
        "answer": "\n\n".join(paragraph * 12 for _ in range(14)),
        "claims": [
            {"text": f"Claim number {i} about workshops.",
             "citations": [{"chunk_id": f"Doc_{i:02d} §1",
                            "doc_id": f"Doc_{i:02d}", "section": "1"}]}
            for i in range(1, 31)
        ],
        "citations": [f"Doc_{i:02d} §1" for i in range(1, 31)],
    }
    pdf = answer_to_pdf(long_answer)
    assert pdf.startswith(b"%PDF")
    assert pdf.rstrip().endswith(b"%%EOF")
    _assert_valid_xref(pdf)
    pages = _page_count(pdf)
    assert pages > 1
    assert f"Page {pages} of {pages}".encode() in pdf
    assert b"Doc_30" in pdf  # last source survived pagination


def test_pdf_special_characters_do_not_break_structure():
    pdf = answer_to_pdf({
        "question": "Cost (approx) \\ path?",
        "answer": "It costs (about) \\500 at the café — ₹500 → done "
                  "⚠ दिल्ली ānanda.",
        "claims": [{"text": "Parentheses (like this) and a \\ backslash.",
                    "citations": [{"chunk_id": "Doc_01 §1",
                                   "doc_id": "Doc_01", "section": "1"}]}],
        "citations": ["Doc_01 §1"],
    })
    assert pdf.startswith(b"%PDF")
    assert pdf.rstrip().endswith(b"%%EOF")
    _assert_valid_xref(pdf)
    # PDF literal-string escaping is applied inside the content stream.
    assert rb"\(approx\)" in pdf
    assert rb"\\500" in pdf
    assert rb"\\ backslash" in pdf
    # Latin-1 text is kept; the rest is transliterated deterministically.
    assert "café".encode("latin-1") in pdf
    assert b"Rs. 500" in pdf
    assert b"-> done" in pdf
    assert rb"\(!\)" in pdf  # ⚠ -> (!) , with PDF-escaped parentheses
    assert b"ananda" in pdf          # ā reduced to its ASCII base
    assert b"??????" in pdf          # Devanagari -> '?' placeholders
    assert "दिल्ली".encode("utf-8") not in pdf


def test_pdf_tolerates_missing_fields_and_empty_answer():
    for payload in ({}, {"answer": "Only this."},
                    {"citations": ["KB_SEC_010 §3"]}):
        pdf = answer_to_pdf(payload)
        assert pdf.startswith(b"%PDF")
        assert pdf.rstrip().endswith(b"%%EOF")
        _assert_valid_xref(pdf)
        assert _page_count(pdf) == 1
        assert b"Exported from prism" in pdf
    assert b"Security doc 10" in answer_to_pdf(
        {"citations": ["KB_SEC_010 §3"]})
