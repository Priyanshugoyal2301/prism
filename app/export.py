"""Answer export: Markdown and PDF renderings of a cited prism answer.

Both renderers accept the ``AskResponse`` dict shape (see app/schemas.py):

    {
        "question": str,                     # optional if passed separately
        "answer": str,                       # answer text, may carry
                                             # "[Doc_01 §1]" style markers
        "claims": [
            {"text": str, "is_uncertain": bool,
             "citations": [{"chunk_id": "KB_HR_001 §2", "doc_id": "KB_HR_001",
                            "section": "2", "support_score": float,
                            "verified": bool}]},
        ],
        "citations": ["KB_HR_001 §2", ...],  # flat chunk_id list
        "uncertainty": str,
        "late_detail": str | None,
    }

Every field is optional; missing pieces are simply omitted.  Citation
entries may also carry an excerpt under ``text`` / ``excerpt`` / ``snippet``
/ ``chunk_text`` and a document title under ``title`` / ``doc_title`` /
``document_title`` / ``label`` -- when present they are shown in Sources.
A top-level ``sources`` list or an ``evidence`` mapping/list of chunks is
merged in the same way, so a caller that has chunk text to hand can pass
it along without changing the core shape.

PDF notes / limitations
-----------------------
The PDF writer is hand-rolled on the standard library only (no new
dependencies): PDF 1.4, A4 pages, the core Helvetica / Helvetica-Bold /
Helvetica-Oblique fonts (not embedded), wrapped text with pagination and
a page footer, and uncompressed content streams.

Core Helvetica uses WinAnsiEncoding, which covers Latin-1 text.  Text is
therefore normalised deterministically before it is drawn:

* characters WinAnsi can represent (e.g. ``é``, ``§``, ``·``) are kept;
* common typographic symbols are transliterated (``—`` -> ``-``,
  ``“ ”`` -> ``"``, ``→`` -> ``->``, ``₹`` -> ``Rs.``, ``⚠`` -> ``(!)``);
* anything else is decomposed with Unicode NFKD and reduced to its ASCII
  base where one exists (``ā`` -> ``a``), and replaced with ``?``
  otherwise (for example Devanagari, CJK and emoji).

So a PDF export of non-Latin script will show ``?`` placeholders; the
Markdown export always preserves the original Unicode text.  There are
no clickable links, bookmarks or images in the PDF.
"""

from __future__ import annotations

import re
import textwrap
import unicodedata
from typing import Any, Optional

__all__ = ["answer_to_markdown", "answer_to_pdf"]

# Mirrors the plain-language document labels used by the console UI.
_DOC_DOMAINS = {
    "HR": "HR",
    "IT": "IT",
    "FIN": "Finance",
    "ENG": "Engineering",
    "SEC": "Security",
    "SUP": "Support",
    "SAL": "Sales",
    "FAC": "Facilities",
    "TRV": "Travel",
}

_EXCERPT_LIMIT = 600


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation of the AskResponse dict
# ─────────────────────────────────────────────────────────────────────────────

def _as_dict(value: Any) -> dict:
    """Accept a dict, or an object with ``model_dump`` (e.g. AskResponse)."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return dumped
    raise TypeError(
        "answer must be a dict (the AskResponse shape), "
        f"got {type(value).__name__}"
    )


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _pretty_doc_id(doc_id: str) -> str:
    """Plain-language document label, matching the console UI."""
    doc_id = _clean_text(doc_id)
    match = re.match(r"^KB_([A-Za-z]+)_(\d+)$", doc_id)
    if match:
        domain = _DOC_DOMAINS.get(match.group(1).upper(), match.group(1).upper())
        return f"{domain} doc {int(match.group(2))}"
    match = re.match(r"^Doc_(\d+)$", doc_id)
    if match:
        return f"Doc {int(match.group(1))}"
    return doc_id.replace("_", " ").strip()


def _section_label(section: str) -> str:
    section = _clean_text(section).lstrip("§").strip()
    if not section:
        return ""
    if section.lower().startswith("section "):
        return "Section " + section[len("section "):].strip()
    # Numeric sections read as "Section 2.3"; named sections stand alone.
    if re.fullmatch(r"[\d][\d.\-]*", section):
        return f"Section {section}"
    return section


def _split_chunk_id(chunk_id: str) -> tuple[str, str]:
    """'KB_HR_001 §2' -> ('KB_HR_001', '2'); tolerates a missing section."""
    chunk_id = _clean_text(chunk_id)
    if "§" in chunk_id:
        doc_id, _, section = chunk_id.partition("§")
        return doc_id.strip(), section.strip()
    return chunk_id, ""


def _first_text(entry: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        text = _clean_text(entry.get(key))
        if text:
            return text
    metadata = entry.get("metadata")
    if isinstance(metadata, dict):
        for key in keys:
            text = _clean_text(metadata.get(key))
            if text:
                return text
    return ""


class _Source:
    __slots__ = ("chunk_id", "doc_id", "section", "title", "excerpt", "verified")

    def __init__(self) -> None:
        self.chunk_id = ""
        self.doc_id = ""
        self.section = ""
        self.title = ""
        self.excerpt = ""
        self.verified: Optional[bool] = None

    @property
    def label(self) -> str:
        name = self.title or _pretty_doc_id(self.doc_id) or "Source"
        section = _section_label(self.section)
        return f"{name} · {section}" if section else name


def _merge_source(sources: list[_Source], by_key: dict[str, _Source],
                  entry: Any) -> Optional[_Source]:
    """Add (or enrich) one citation entry; returns the stored source."""
    if entry is None:
        return None
    if isinstance(entry, str):
        entry = {"chunk_id": entry}
    entry = _as_dict(entry)
    if not entry:
        return None

    chunk_id = _clean_text(entry.get("chunk_id") or entry.get("id"))
    doc_id = _clean_text(entry.get("doc_id") or entry.get("document_id"))
    section = _clean_text(entry.get("section"))
    if chunk_id and (not doc_id or not section):
        split_doc, split_section = _split_chunk_id(chunk_id)
        doc_id = doc_id or split_doc
        section = section or split_section
    if doc_id and "§" in doc_id:  # doc_id sometimes carries the section
        split_doc, split_section = _split_chunk_id(doc_id)
        doc_id, section = split_doc, section or split_section
    if not chunk_id and doc_id:
        chunk_id = f"{doc_id} §{section}" if section else doc_id
    if not chunk_id and not doc_id:
        return None

    key = chunk_id or f"{doc_id} §{section}"
    source = by_key.get(key)
    if source is None:
        source = _Source()
        source.chunk_id = chunk_id
        source.doc_id = doc_id
        source.section = section
        by_key[key] = source
        sources.append(source)
    # Enrich with anything this entry knows that an earlier one did not.
    source.doc_id = source.doc_id or doc_id
    source.section = source.section or section
    source.title = source.title or _first_text(
        entry, ("title", "doc_title", "document_title", "label", "plain_label"))
    excerpt = _first_text(
        entry, ("excerpt", "snippet", "chunk_text", "text", "content"))
    if excerpt and len(excerpt) > len(source.excerpt):
        source.excerpt = excerpt
    if source.verified is None and isinstance(entry.get("verified"), bool):
        source.verified = entry["verified"]
    return source


def _normalise(answer: Any, question: Optional[str]) -> dict:
    data = _as_dict(answer)
    turn_record = data.get("turn_record")
    turn_record = turn_record if isinstance(turn_record, dict) else {}

    resolved_question = _clean_text(question) or _clean_text(data.get("question"))
    answer_text = _clean_text(data.get("answer")) or _clean_text(
        turn_record.get("answer"))

    sources: list[_Source] = []
    by_key: dict[str, _Source] = {}

    claims: list[dict] = []
    raw_claims = data.get("claims")
    if isinstance(raw_claims, list):
        for raw in raw_claims:
            if isinstance(raw, str):
                raw = {"text": raw}
            if not isinstance(raw, dict):
                raw = _as_dict(raw)
            text = _clean_text(raw.get("text"))
            if not text:
                continue
            markers: list[int] = []
            raw_citations = raw.get("citations")
            if isinstance(raw_citations, list):
                for citation in raw_citations:
                    source = _merge_source(sources, by_key, citation)
                    if source is not None:
                        index = sources.index(source) + 1
                        if index not in markers:
                            markers.append(index)
            claims.append({
                "text": text,
                "markers": markers,
                "is_uncertain": bool(raw.get("is_uncertain")),
            })

    # Flat citation list, then any richer source/evidence payloads.
    for key in ("citations", "sources"):
        entries = data.get(key)
        if isinstance(entries, list):
            for entry in entries:
                _merge_source(sources, by_key, entry)
    if isinstance(turn_record.get("citations"), list):
        for entry in turn_record["citations"]:
            _merge_source(sources, by_key, entry)
    evidence = data.get("evidence")
    if isinstance(evidence, dict):
        for chunk_id, chunk in evidence.items():
            if isinstance(chunk, dict):
                _merge_source(sources, by_key,
                              {"chunk_id": chunk_id, **chunk})
            else:
                _merge_source(sources, by_key,
                              {"chunk_id": chunk_id, "text": chunk})
    elif isinstance(evidence, list):
        for entry in evidence:
            _merge_source(sources, by_key, entry)

    if not answer_text and claims:
        answer_text = "\n\n".join(claim["text"] for claim in claims)

    return {
        "question": resolved_question,
        "late_detail": _clean_text(data.get("late_detail")),
        "answer": answer_text,
        "claims": claims,
        "sources": sources,
        "uncertainty": _clean_text(data.get("uncertainty"))
        or _clean_text(turn_record.get("uncertainty")),
    }


def _excerpt(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > _EXCERPT_LIMIT:
        text = text[:_EXCERPT_LIMIT].rstrip() + "…"
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Markdown
# ─────────────────────────────────────────────────────────────────────────────

def _md_escape_line(line: str) -> str:
    """Escape Markdown that would change the structure of the export.

    Deliberately targeted rather than blanket-escaping: ordinary prose,
    identifiers such as ``Doc_01`` and citation markers such as
    ``[Doc_01 §1]`` stay readable and verbatim, while emphasis, code,
    links, raw HTML, tables and line-leading heading/list/quote markers
    in user or document text cannot inject structure.
    """
    line = line.replace("\\", "\\\\")
    line = line.replace("`", "\\`").replace("*", "\\*").replace("|", "\\|")
    line = line.replace("~~", "\\~\\~")
    # Raw HTML / autolinks.
    line = re.sub(r"<(?=[A-Za-z/!])", r"\\<", line)
    # Link / image syntax: [text](url), [text][ref], ![alt](url).
    line = re.sub(r"(!?)\[([^\]]*)\](?=[(\[])", r"\1\\[\2\\]", line)
    # Underscore emphasis (intraword underscores, as in Doc_01, are inert
    # in CommonMark and are left alone).
    line = re.sub(r"(?<![A-Za-z0-9])_(?=\S)", r"\\_", line)
    line = re.sub(r"(?<=\S)_(?![A-Za-z0-9])", r"\\_", line)
    # Line-leading structure: heading, quote, list, thematic break, setext.
    stripped = line.lstrip()
    indent = line[:len(line) - len(stripped)]
    if re.match(r"(#{1,6}\s|>\s?|[-+*]\s|([-*_]\s*){3,}$|={3,}\s*$)", stripped):
        line = indent + "\\" + stripped
    else:
        match = re.match(r"(\d{1,9})([.)])(\s)", stripped)
        if match:
            line = (f"{indent}{match.group(1)}\\{match.group(2)}"
                    f"{stripped[match.end(2):]}")
    return line


def _md_escape(text: str) -> str:
    return "\n".join(_md_escape_line(line) for line in text.splitlines())


def answer_to_markdown(answer: dict, question: Optional[str] = None) -> str:
    """Render an AskResponse dict as a self-contained Markdown document."""
    doc = _normalise(answer, question)
    lines: list[str] = ["# prism answer", ""]

    if doc["question"]:
        lines += ["## Question", "", _md_escape(doc["question"]), ""]
    if doc["late_detail"]:
        lines += ["## Late detail", "", _md_escape(doc["late_detail"]), ""]

    lines += ["## Answer", ""]
    lines.append(_md_escape(doc["answer"])
                 if doc["answer"] else "No answer text was provided.")
    lines.append("")

    if doc["claims"]:
        lines += ["## Claims", ""]
        for claim in doc["claims"]:
            markers = "".join(f" [{index}]" for index in claim["markers"])
            uncertain = " *(uncertain)*" if claim["is_uncertain"] else ""
            text = _md_escape(claim["text"]).replace("\n", "\n  ")
            lines.append(f"- {text}{markers}{uncertain}")
        lines.append("")

    if doc["uncertainty"]:
        lines += ["## Uncertainty", "", _md_escape(doc["uncertainty"]), ""]

    lines += ["## Sources", ""]
    if doc["sources"]:
        for index, source in enumerate(doc["sources"], start=1):
            entry = f"{index}. **{_md_escape(source.label)}**"
            if source.chunk_id:
                entry += f" (`{_md_escape(source.chunk_id)}`)"
            if source.verified is False:
                entry += " — not verified"
            lines.append(entry)
            if source.excerpt:
                lines.append(f"   > {_md_escape(_excerpt(source.excerpt))}")
    else:
        lines.append("No sources were cited.")
    lines += ["", "---", "", "Exported from prism", ""]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# PDF (hand-rolled, standard library only)
# ─────────────────────────────────────────────────────────────────────────────

_PAGE_WIDTH = 595.28   # A4, points
_PAGE_HEIGHT = 841.89
_MARGIN = 56.0
_TEXT_WIDTH = _PAGE_WIDTH - 2 * _MARGIN
_TOP = _PAGE_HEIGHT - _MARGIN
_BOTTOM = _MARGIN + 18.0  # room for the footer

# Deterministic transliterations for characters WinAnsi cannot show.
_PDF_TRANSLITERATE = {
    "—": "-", "–": "-", "−": "-", "•": "-", "·": "·",
    "‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"',
    "…": "...", "→": "->", "←": "<-", "↔": "<->",
    "≥": ">=", "≤": "<=", "≠": "!=", "≈": "~",
    "✓": "(yes)", "✔": "(yes)", "✗": "(no)", "✘": "(no)",
    "⚠": "(!)", "★": "*", "☆": "*", "₹": "Rs. ", "₽": "RUB ",
    " ": " ", "​": "", "﻿": "",
}


def _pdf_text(text: str) -> str:
    """Reduce text to what core Helvetica (WinAnsi / Latin-1) can draw.

    See the module docstring for the exact rules.  The result only ever
    contains Latin-1 characters, so it encodes losslessly for the PDF
    content stream.
    """
    out: list[str] = []
    for char in text:
        if char in _PDF_TRANSLITERATE:
            out.append(_PDF_TRANSLITERATE[char])
        elif char == "\n":
            out.append("\n")  # paragraph breaks survive to the wrapper
        elif char in "\r\t":
            out.append(" ")
        elif 0x20 <= ord(char) <= 0x7E or 0xA0 <= ord(char) <= 0xFF:
            out.append(char)  # printable ASCII or Latin-1 supplement
        else:
            decomposed = unicodedata.normalize("NFKD", char)
            ascii_base = "".join(
                part for part in decomposed
                if ord(part) < 0x80 and not unicodedata.combining(part))
            out.append(ascii_base if ascii_base else "?")
    return "".join(out)


def _pdf_escape(text: str) -> bytes:
    """Escape a string for a PDF literal string ``(...)``."""
    raw = _pdf_text(text).encode("latin-1", errors="replace")
    return (raw.replace(b"\\", b"\\\\")
               .replace(b"(", b"\\(")
               .replace(b")", b"\\)")
               .replace(b"\r", b"\\r")
               .replace(b"\n", b"\\n"))


# Approximate Helvetica advance widths, in ems, by character class.  The
# estimates are deliberately a touch wide so wrapped lines stay inside
# the margins without embedding font metrics.
def _char_em(char: str) -> float:
    if char == " ":
        return 0.30
    if char in "ilj.,:;'!|":
        return 0.30
    if char in "ftr()[]{}-":
        return 0.38
    if char in "mwMW":
        return 0.92
    if char.isupper():
        return 0.72
    if char.isdigit():
        return 0.58
    return 0.55


def _wrap(text: str, font_size: float, indent: float = 0.0) -> list[str]:
    """Wrap one paragraph to the text column, honouring explicit breaks."""
    available = _TEXT_WIDTH - indent
    max_chars = max(20, int(available / (font_size * 0.52)))
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            lines.append("")
            continue
        wrapped = textwrap.wrap(
            paragraph, width=max_chars, break_long_words=True,
            break_on_hyphens=False)
        # textwrap counts characters; re-check against estimated widths
        # and split any line that would still overflow the column.
        for line in wrapped:
            while line and sum(_char_em(c) for c in line) * font_size > available:
                cut = line.rfind(" ", 0, len(line) - 1)
                if cut <= 0:
                    # One very long token: hard-split it.
                    width = 0.0
                    cut = 0
                    for char in line:
                        width += _char_em(char) * font_size
                        if width > available:
                            break
                        cut += 1
                    cut = max(cut, 1)
                    lines.append(line[:cut])
                    line = line[cut:].lstrip()
                else:
                    lines.append(line[:cut])
                    line = line[cut + 1:]
            if line:
                lines.append(line)
    return lines


def _layout(doc: dict) -> list[list[tuple[str, str, float, float, float]]]:
    """Paginate into pages of (text, font, size, x, y) draw operations."""
    # Blocks: (text, font, size, leading, space_before, indent)
    blocks: list[tuple[str, str, float, float, float, float]] = [
        ("prism answer", "F2", 18.0, 22.0, 0.0, 0.0),
    ]
    if doc["question"]:
        blocks += [("Question", "F2", 12.5, 16.0, 16.0, 0.0),
                   (doc["question"], "F1", 10.5, 15.0, 2.0, 0.0)]
    if doc["late_detail"]:
        blocks += [("Late detail", "F2", 12.5, 16.0, 16.0, 0.0),
                   (doc["late_detail"], "F1", 10.5, 15.0, 2.0, 0.0)]
    blocks += [("Answer", "F2", 12.5, 16.0, 16.0, 0.0),
               (doc["answer"] or "No answer text was provided.",
                "F1", 10.5, 15.0, 2.0, 0.0)]
    if doc["claims"]:
        blocks.append(("Claims", "F2", 12.5, 16.0, 16.0, 0.0))
        for claim in doc["claims"]:
            markers = "".join(f" [{index}]" for index in claim["markers"])
            uncertain = " (uncertain)" if claim["is_uncertain"] else ""
            blocks.append((f"- {claim['text']}{markers}{uncertain}",
                           "F1", 10.5, 15.0, 4.0, 14.0))
    if doc["uncertainty"]:
        blocks += [("Uncertainty", "F2", 12.5, 16.0, 16.0, 0.0),
                   (doc["uncertainty"], "F1", 10.5, 15.0, 2.0, 0.0)]
    blocks.append(("Sources", "F2", 12.5, 16.0, 16.0, 0.0))
    if doc["sources"]:
        for index, source in enumerate(doc["sources"], start=1):
            entry = f"{index}. {source.label}"
            if source.chunk_id:
                entry += f" ({source.chunk_id})"
            if source.verified is False:
                entry += " - not verified"
            blocks.append((entry, "F1", 10.5, 15.0, 6.0, 14.0))
            if source.excerpt:
                blocks.append((_excerpt(source.excerpt),
                               "F3", 9.5, 13.5, 1.0, 28.0))
    else:
        blocks.append(("No sources were cited.", "F1", 10.5, 15.0, 2.0, 0.0))

    pages: list[list[tuple[str, str, float, float, float]]] = [[]]
    y = _TOP
    for text, font, size, leading, space_before, indent in blocks:
        is_heading = font == "F2" and size > 11
        lines = _wrap(_pdf_text(text), size, indent)
        # Keep a heading with at least the first line that follows it.
        needed = space_before + leading * (2 if is_heading else 1)
        if y - needed < _BOTTOM and pages[-1]:
            pages.append([])
            y = _TOP
            space_before = 0.0
        y -= space_before
        for line in lines:
            if y - leading < _BOTTOM and pages[-1]:
                pages.append([])
                y = _TOP
            y -= leading
            if line:
                pages[-1].append((line, font, size, _MARGIN + indent, y))
    return pages


def _content_stream(page: list[tuple[str, str, float, float, float]],
                    page_number: int, page_count: int) -> bytes:
    ops: list[bytes] = []
    for text, font, size, x, y in page:
        ops.append(
            b"BT /" + font.encode("ascii")
            + f" {size:.1f} Tf 0 g {x:.2f} {y:.2f} Td (".encode("ascii")
            + _pdf_escape(text) + b") Tj ET")
    footer = f"Exported from prism  |  Page {page_number} of {page_count}"
    ops.append(
        b"BT /F1 8.0 Tf 0.45 g "
        + f"{_MARGIN:.2f} {_MARGIN - 24:.2f} Td (".encode("ascii")
        + _pdf_escape(footer) + b") Tj ET")
    return b"\n".join(ops) + b"\n"


def answer_to_pdf(answer: dict, question: Optional[str] = None) -> bytes:
    """Render an AskResponse dict as a valid multi-page PDF 1.4 document.

    Standard library only; see the module docstring for the character
    set limitation (Latin-1 via core Helvetica) and other limits.
    """
    doc = _normalise(answer, question)
    pages = _layout(doc)

    # Object plan: 1 catalog, 2 page tree, 3-5 fonts, then a page and a
    # content object per page, then the info dictionary.
    font_ids = {"F1": 3, "F2": 4, "F3": 5}
    first_page_id = 6
    page_ids = [first_page_id + 2 * i for i in range(len(pages))]
    info_id = first_page_id + 2 * len(pages)

    objects: dict[int, bytes] = {}
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode()
    objects[3] = (b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
                  b"/Encoding /WinAnsiEncoding >>")
    objects[4] = (b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold "
                  b"/Encoding /WinAnsiEncoding >>")
    objects[5] = (b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique "
                  b"/Encoding /WinAnsiEncoding >>")
    resources = (
        "<< /Font << "
        + " ".join(f"/{name} {obj} 0 R" for name, obj in font_ids.items())
        + " >> >>")
    for index, page in enumerate(pages):
        page_id = page_ids[index]
        content_id = page_id + 1
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 {_PAGE_WIDTH:.2f} {_PAGE_HEIGHT:.2f}] "
            f"/Resources {resources} /Contents {content_id} 0 R >>"
        ).encode()
        stream = _content_stream(page, index + 1, len(pages))
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode()
            + stream + b"endstream")
    objects[info_id] = (
        b"<< /Title (prism answer) /Creator (prism) /Producer (prism) >>")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for object_id in sorted(objects):
        offsets[object_id] = len(out)
        out += f"{object_id} 0 obj\n".encode() + objects[object_id] + b"\nendobj\n"

    xref_offset = len(out)
    size = info_id + 1
    out += f"xref\n0 {size}\n".encode()
    out += b"0000000000 65535 f \n"
    for object_id in range(1, size):
        out += f"{offsets[object_id]:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {size} /Root 1 0 R /Info {info_id} 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n").encode()
    return bytes(out)
