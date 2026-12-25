"""Extra ingest formats: Notion / Confluence exports, generic zips, OCR hook.

Everything here produces the same document dicts as
:func:`app.ingest.ingest_bytes`::

    {"doc_id": "Doc_my_notes", "title": "My Notes",
     "sections": [{"id": "§1", "heading": "Intro", "body": "..."}],
     "metadata": {"source_file": "folder/My Notes.md",
                  "source_format": "notion"}}

Standard library only (``zipfile``, ``csv``, ``xml``, ``html.parser``), so
the slim image needs no new dependencies. The one exception is OCR, which
shells out to the optional ``tesseract`` CLI when it is installed and
raises :class:`OCRUnavailableError` with install instructions when it is
not — OCR is never silently faked.

Zip safety limits (module constants, enforced by the shared reader):

- ``MAX_ZIP_ENTRIES``        max entries in one archive
- ``MAX_ZIP_FILE_BYTES``     max uncompressed size of a single entry
- ``MAX_ZIP_TOTAL_BYTES``    max uncompressed size of the whole archive
- ``MAX_COMPRESSION_RATIO``  max uncompressed/compressed ratio for entries
  larger than ``RATIO_CHECK_MIN_BYTES`` (zip-bomb sanity check)

Entries with path-traversal names (``../``, absolute paths, drive letters)
and symlink / non-regular entries are skipped, never extracted — nothing in
this module writes archive contents to disk at all; entries are read into
memory under the caps above.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from app.ingest import _sections_from_markdown, chunk_text, ingest_bytes, slugify

__all__ = [
    "MAX_ZIP_ENTRIES",
    "MAX_ZIP_FILE_BYTES",
    "MAX_ZIP_TOTAL_BYTES",
    "MAX_COMPRESSION_RATIO",
    "OCRUnavailableError",
    "ingest_notion_export",
    "ingest_confluence_export",
    "ingest_generic_zip",
    "detect_and_ingest",
    "ocr_image",
    "ocr_pdf",
    "looks_like_scanned_pdf",
]

# Uploads are capped at 8 MB total before this code runs; expansion
# caps stay in that neighbourhood so a small archive cannot pin
# hundreds of MB of parsed text in memory.
MAX_ZIP_ENTRIES = 500
MAX_ZIP_FILE_BYTES = 4 * 1024 * 1024         # per entry, uncompressed
MAX_ZIP_TOTAL_BYTES = 16 * 1024 * 1024       # whole archive, uncompressed
MAX_COMPRESSION_RATIO = 100                  # uncompressed : compressed
RATIO_CHECK_MIN_BYTES = 256 * 1024           # ratio check above 256 KB
MAX_OCR_PAGES = 20                           # scanned-PDF OCR page cap
MAX_CSV_ROWS = 20_000
MAX_CSV_COLS = 200
MAX_CSV_FIELD_CHARS = 65_536
CSV_ROWS_PER_SECTION = 25

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
# Notion appends a 32-char hex id (or a UUID) to exported file names.
_NOTION_ID_SUFFIX = re.compile(
    r"\s+(?:[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------
# Safe zip reading
# --------------------------------------------------------------------------

def _is_unsafe_name(name: str) -> bool:
    """True for absolute paths, drive-letter paths and ``..`` traversal."""
    if name.startswith(("/", "\\")) or re.match(r"^[a-zA-Z]:", name):
        return True
    return ".." in name.replace("\\", "/").split("/")


def _read_zip(data: bytes, label: str = "archive.zip") -> list[tuple[str, bytes]]:
    """Read a zip fully into memory under the safety caps.

    Returns ``[(arcname, bytes), ...]`` sorted by name, directories and
    unsafe entries (traversal names, symlinks, non-regular files) skipped.
    Raises ``ValueError`` with a clear message for a corrupt archive or
    any limit breach.
    """
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ValueError(f"{label}: not a valid zip archive.") from None
    infos = zf.infolist()
    if len(infos) > MAX_ZIP_ENTRIES:
        raise ValueError(
            f"{label}: {len(infos)} entries exceeds the {MAX_ZIP_ENTRIES}-entry "
            "archive limit."
        )
    total = 0
    entries: list[tuple[str, bytes]] = []
    for info in infos:
        name = info.filename.replace("\\", "/")
        if info.is_dir() or not name.strip("/"):
            continue
        if _is_unsafe_name(info.filename):
            continue  # path traversal / absolute path: skip, never extract
        mode = info.external_attr >> 16
        # Many writers store permission bits only (no file-type bits);
        # reject only entries that declare a non-regular type (symlink…).
        if stat.S_IFMT(mode) and not stat.S_ISREG(mode):
            continue
        if info.flag_bits & 0x1:
            raise ValueError(f"{label}: entry {name!r} is encrypted; "
                             "export it without a password first.")
        if info.file_size > MAX_ZIP_FILE_BYTES:
            raise ValueError(
                f"{label}: entry {name!r} is {info.file_size // (1024 * 1024)} MB "
                f"uncompressed, over the {MAX_ZIP_FILE_BYTES // (1024 * 1024)} MB "
                "per-file limit."
            )
        total += info.file_size
        if total > MAX_ZIP_TOTAL_BYTES:
            raise ValueError(
                f"{label}: archive expands past the "
                f"{MAX_ZIP_TOTAL_BYTES // (1024 * 1024)} MB total uncompressed limit."
            )
        if info.file_size > RATIO_CHECK_MIN_BYTES:
            ratio = info.file_size / max(1, info.compress_size)
            if ratio > MAX_COMPRESSION_RATIO:
                raise ValueError(
                    f"{label}: entry {name!r} has a {ratio:.0f}:1 compression "
                    f"ratio (limit {MAX_COMPRESSION_RATIO}:1); refusing a "
                    "possible zip bomb."
                )
        try:
            chunks, got = [], 0
            with zf.open(info) as fh:
                while True:
                    chunk = fh.read(256 * 1024)
                    if not chunk:
                        break
                    got += len(chunk)
                    if got > MAX_ZIP_FILE_BYTES:
                        raise ValueError(
                            f"{label}: entry {name!r} expands past the "
                            f"{MAX_ZIP_FILE_BYTES // (1024 * 1024)} MB per-file limit.")
                    chunks.append(chunk)
            raw = b"".join(chunks)
        except ValueError:
            raise
        except (zipfile.BadZipFile, RuntimeError, OSError) as e:
            raise ValueError(f"{label}: could not read entry {name!r} ({e}).") from None
        if len(raw) != info.file_size:
            raise ValueError(f"{label}: entry {name!r} size mismatch; archive is corrupt.")
        entries.append((name, raw))
    entries.sort(key=lambda item: item[0])
    return entries


# --------------------------------------------------------------------------
# Document construction (same shape as app.ingest.ingest_bytes)
# --------------------------------------------------------------------------

def _make_doc(title: str, stem: str, source_file: str, source_format: str,
              raw_sections: list[tuple[str, str]],
              chunk_words: int, overlap_words: int) -> dict | None:
    sections = []
    for heading, body in raw_sections:
        for piece in chunk_text(body, chunk_words, overlap_words):
            sections.append({"id": f"§{len(sections) + 1}",
                             "heading": heading, "body": piece})
    if not sections:
        return None
    return {
        "doc_id": f"Doc_{slugify(stem)}",
        "title": title,
        "sections": sections,
        "metadata": {"source_file": source_file, "source_format": source_format},
    }


def _dedupe_doc_ids(docs: list[dict]) -> list[dict]:
    """Keep doc_ids unique when folders contain same-titled pages."""
    seen: dict[str, int] = {}
    for doc in docs:
        base = doc["doc_id"]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            doc["doc_id"] = f"{base}_{seen[base]}"
    return docs


def _clean_stem(arcname: str) -> str:
    """File stem with Notion's trailing page-id hash removed."""
    return _NOTION_ID_SUFFIX.sub("", Path(arcname).stem).strip() or Path(arcname).stem


def _stem_title(stem: str) -> str:
    return stem.replace("_", " ").replace("-", " ").strip() or "Untitled"


# --- HTML pages (Notion / Confluence): strip nav, scripts, styles, chrome ---

_SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer",
              "form", "button", "svg", "iframe"}
_VOID_TAGS = {"br", "img", "meta", "link", "input", "hr", "col", "source"}
_SKIP_MARKERS = ("breadcrumb", "page-metadata", "aui-nav", "navigation",
                 "sidebar", "site-footer", "page-footer")
_BLOCK_TAGS = {"h1", "h2", "h3", "p", "li", "blockquote", "pre", "td", "th"}


class _PageParser(HTMLParser):
    """Title + heading/paragraph blocks; page chrome is dropped."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title: str | None = None
        self.first_h1: str | None = None
        self.blocks: list[str] = []
        self._skip_stack: list[str] = []
        self._tag: str | None = None
        self._buf: list[str] = []

    def _flush(self) -> None:
        if self._tag is None:
            return
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        if text:
            if self._tag == "title":
                self.title = text
            elif self._tag in ("h1", "h2", "h3"):
                if self._tag == "h1" and self.first_h1 is None:
                    self.first_h1 = text
                self.blocks.append(f"## {text}")
            else:
                self.blocks.append(text)
        self._tag, self._buf = None, []

    def handle_starttag(self, tag, attrs):
        if self._skip_stack:
            if tag not in _VOID_TAGS:
                self._skip_stack.append(tag)
            return
        attr_text = " ".join(f"{k}={v}" for k, v in attrs if v).lower()
        if tag in _SKIP_TAGS or any(m in attr_text for m in _SKIP_MARKERS):
            if tag not in _VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag == "br" and self._tag:
            self._buf.append(" ")
        elif tag == "title" or tag in _BLOCK_TAGS:
            self._flush()
            self._tag, self._buf = tag, []

    def handle_endtag(self, tag):
        if self._skip_stack:
            if tag in self._skip_stack:
                while self._skip_stack and self._skip_stack.pop() != tag:
                    pass
            return
        if tag == self._tag:
            self._flush()

    def handle_data(self, data):
        if not self._skip_stack and self._tag:
            self._buf.append(data)


def _parse_html_page(data: bytes) -> tuple[str | None, str | None, str]:
    """Return (title-tag text, first h1, markdown-ish body text)."""
    parser = _PageParser()
    parser.feed(data.decode("utf-8", errors="replace"))
    parser.close()
    parser._flush()
    return parser.title, parser.first_h1, "\n\n".join(parser.blocks)


def _html_doc(arcname: str, data: bytes, source_format: str,
              chunk_words: int, overlap_words: int) -> dict | None:
    title_tag, h1, text = _parse_html_page(data)
    _, raw = _sections_from_markdown(text)
    stem = _clean_stem(arcname)
    title = h1 or title_tag or _stem_title(stem)
    if source_format == "confluence" and not h1 and title_tag:
        # Confluence <title> looks like "Page - Space Name - Confluence".
        title = re.sub(r"\s+-\s+Confluence\s*$", "", title_tag).strip() or title
    return _make_doc(title, stem, arcname, source_format, raw,
                     chunk_words, overlap_words)


# --- CSV (Notion databases and plain .csv) ---

def _csv_doc(arcname: str, data: bytes, source_format: str,
             chunk_words: int, overlap_words: int) -> dict | None:
    text = data.decode("utf-8-sig", errors="replace")
    if not text.strip():
        return None
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    csv.field_size_limit(MAX_CSV_FIELD_CHARS)
    try:
        rows = []
        for row in csv.reader(io.StringIO(text), dialect):
            if len(row) > MAX_CSV_COLS:
                raise ValueError(
                    f"{arcname}: CSV row has {len(row)} columns, over the "
                    f"{MAX_CSV_COLS}-column limit.")
            if any(cell.strip() for cell in row):
                rows.append(row)
            if len(rows) > MAX_CSV_ROWS:
                raise ValueError(
                    f"{arcname}: CSV exceeds the {MAX_CSV_ROWS}-row limit.")
    except csv.Error as e:
        raise ValueError(f"{arcname}: could not parse CSV ({e}).") from None
    if len(rows) < 2:
        return None  # header only (or empty): nothing to search
    header = [cell.strip() or f"Column {i + 1}" for i, cell in enumerate(rows[0])]
    lines = []
    for row in rows[1:]:
        cells = (row + [""] * len(header))[: len(header)]
        pairs = [f"{h}: {c.strip()}" for h, c in zip(header, cells) if c.strip()]
        if pairs:
            lines.append("; ".join(pairs))
    if not lines:
        return None
    raw = []
    for start in range(0, len(lines), CSV_ROWS_PER_SECTION):
        batch = lines[start:start + CSV_ROWS_PER_SECTION]
        raw.append((f"Rows {start + 1}–{start + len(batch)}",
                    "\n\n".join(batch)))
    stem = _clean_stem(arcname)
    return _make_doc(_stem_title(stem), stem, arcname, source_format, raw,
                     chunk_words, overlap_words)


def _ingest_inner(arcname: str, data: bytes, source_format: str,
                  chunk_words: int, overlap_words: int) -> dict | None:
    """One archive entry / single file -> doc dict, or None to skip it.

    Unsupported types, empty files and unreadable inner files (e.g. a PDF
    when the optional pypdf is missing) are skipped rather than failing
    the whole archive.
    """
    if not data.strip():
        return None
    suffix = Path(arcname).suffix.lower()
    if suffix == ".csv":
        return _csv_doc(arcname, data, source_format, chunk_words, overlap_words)
    if suffix in (".html", ".htm"):
        return _html_doc(arcname, data, source_format, chunk_words, overlap_words)
    if suffix in (".txt", ".md", ".markdown", ".pdf", ".docx"):
        # Pass the id-hash-free name so doc_id/title stay readable; the
        # original archive path is kept in metadata below.
        clean_name = _clean_stem(arcname) + suffix
        try:
            doc = ingest_bytes(clean_name, data, chunk_words, overlap_words)
        except (RuntimeError, ValueError):
            return None
        if doc is not None:
            doc["metadata"] = {"source_file": arcname,
                               "source_format": source_format}
        return doc
    return None


# --------------------------------------------------------------------------
# Notion / Confluence / generic archives
# --------------------------------------------------------------------------

def _notion_docs(entries: list[tuple[str, bytes]],
                 chunk_words: int, overlap_words: int) -> list[dict]:
    docs = []
    for arcname, raw in entries:
        # Notion exports also carry images/attachments; _ingest_inner
        # returns None for anything that is not a page or database.
        doc = _ingest_inner(arcname, raw, "notion", chunk_words, overlap_words)
        if doc is not None:
            docs.append(doc)
    return _dedupe_doc_ids(docs)


def ingest_notion_export(data: bytes, chunk_words: int = 300,
                         overlap_words: int = 40) -> list[dict]:
    """Ingest a Notion workspace/page export zip.

    Markdown and HTML pages become documents (nested folders included,
    duplicate titles kept with unique doc_ids, empty files skipped);
    CSV databases become one document each with rows rendered as
    readable ``Column: value`` text.
    """
    return _notion_docs(_read_zip(data, "notion-export.zip"),
                        chunk_words, overlap_words)


def _confluence_entities_docs(data: bytes, arcname: str,
                              chunk_words: int, overlap_words: int) -> list[dict]:
    """Best-effort parse of a Confluence ``entities.xml`` space export.

    Used only when the archive has no HTML pages. Page objects carry the
    title and references to BodyContent objects holding the storage-format
    body; bodies are run through the same HTML text extractor. Returns []
    on anything unexpected rather than guessing.
    """
    if b"<!ENTITY" in data:
        return []  # refuse DTD entity definitions outright
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError:
        return []
    bodies: dict[str, str] = {}
    pages: list[tuple[str, list[str]]] = []
    for obj in root.iter("object"):
        cls = (obj.get("class") or "").rsplit(".", 1)[-1]
        obj_id = (obj.findtext("id") or "").strip()
        props = {p.get("name"): p for p in obj.findall("property")}
        if cls == "BodyContent" and obj_id and "body" in props:
            body_el = props["body"]
            if len(body_el):  # body stored as nested XML, not CDATA text
                bodies[obj_id] = "".join(
                    ElementTree.tostring(child, encoding="unicode")
                    for child in body_el)
            else:
                bodies[obj_id] = body_el.text or ""
        elif cls == "Page" and "title" in props:
            refs: list[str] = []
            container = props.get("bodyContents")
            if container is not None:
                refs = [(el.text or "").strip()
                        for el in container.iter("element") if (el.text or "").strip()]
            pages.append(((props["title"].text or "").strip(), refs))
    docs = []
    ordered_bodies = list(bodies.values())
    for i, (title, refs) in enumerate(pages):
        body_html = "\n".join(bodies[r] for r in refs if r in bodies)
        if not body_html and len(ordered_bodies) == len(pages):
            body_html = ordered_bodies[i]  # unlinked export: pair in order
        if not title or not body_html.strip():
            continue
        _, _, text = _parse_html_page(body_html.encode("utf-8", errors="replace"))
        _, raw = _sections_from_markdown(text)
        doc = _make_doc(title, title, arcname, "confluence", raw,
                        chunk_words, overlap_words)
        if doc is not None:
            docs.append(doc)
    return docs


def _confluence_docs(entries: list[tuple[str, bytes]],
                     chunk_words: int, overlap_words: int) -> list[dict]:
    html_entries = [(n, d) for n, d in entries
                    if Path(n).suffix.lower() in (".html", ".htm")]
    docs = []
    for arcname, raw in entries:
        suffix = Path(arcname).suffix.lower()
        # index.html is the export's table of contents, not a page.
        if Path(arcname).name.lower() == "index.html" and len(html_entries) > 1:
            continue
        if suffix == ".xml":
            continue  # entities.xml handled below, only if needed
        doc = _ingest_inner(arcname, raw, "confluence", chunk_words, overlap_words)
        if doc is not None:
            docs.append(doc)
    if not docs:
        for arcname, raw in entries:
            if Path(arcname).name.lower() == "entities.xml":
                docs = _confluence_entities_docs(raw, arcname,
                                                 chunk_words, overlap_words)
                break
    return _dedupe_doc_ids(docs)


def ingest_confluence_export(data: bytes, chunk_words: int = 300,
                             overlap_words: int = 40) -> list[dict]:
    """Ingest a Confluence space export zip.

    HTML pages become documents with navigation, scripts, styles and
    page chrome stripped (the export's ``index.html`` contents page is
    skipped). Supported attachments (txt/md/pdf/docx/csv) are ingested
    too. If the archive contains only ``entities.xml``, page titles and
    bodies are parsed from it with the standard-library XML parser.
    """
    return _confluence_docs(_read_zip(data, "confluence-export.zip"),
                            chunk_words, overlap_words)


def _generic_docs(entries: list[tuple[str, bytes]],
                  chunk_words: int, overlap_words: int) -> list[dict]:
    docs = []
    for arcname, raw in entries:
        doc = _ingest_inner(arcname, raw, "zip", chunk_words, overlap_words)
        if doc is not None:
            docs.append(doc)
    return _dedupe_doc_ids(docs)


def ingest_generic_zip(data: bytes, chunk_words: int = 300,
                       overlap_words: int = 40) -> list[dict]:
    """Ingest any zip of supported files (txt/md/html/csv/pdf/docx)."""
    return _generic_docs(_read_zip(data, "archive.zip"),
                         chunk_words, overlap_words)


def _sniff_zip(entries: list[tuple[str, bytes]]) -> str:
    """Classify an archive as 'notion', 'confluence' or 'generic'."""
    names = [name for name, _ in entries]
    if any(Path(n).name.lower() == "entities.xml" for n in names):
        return "confluence"
    # Notion: CSV databases, or page files carrying the 32-hex id suffix.
    if any(Path(n).suffix.lower() == ".csv" for n in names):
        return "notion"
    if any(_NOTION_ID_SUFFIX.search(Path(n).stem) for n in names):
        return "notion"
    for name, raw in entries:
        if Path(name).suffix.lower() in (".html", ".htm"):
            head = raw[:65536]
            if b"wiki-content" in head or b"Confluence" in head:
                return "confluence"
    return "generic"


# --------------------------------------------------------------------------
# OCR hook (optional tesseract CLI; honest when unavailable)
# --------------------------------------------------------------------------

class OCRUnavailableError(RuntimeError):
    """Raised when OCR is requested but tesseract is not installed."""


_OCR_INSTALL_HINT = (
    "OCR requires the tesseract command-line tool, which is not installed "
    "on this machine. Install it with `sudo apt install tesseract-ocr` "
    "(Debian/Ubuntu), `brew install tesseract` (macOS), or the Windows "
    "installer from the UB-Mannheim tesseract releases, then retry — or "
    "convert the file to .txt/.md first."
)


def _require_tesseract() -> str:
    exe = shutil.which("tesseract")
    if not exe:
        raise OCRUnavailableError(_OCR_INSTALL_HINT)
    return exe


def ocr_image(data: bytes, name: str = "image.png", lang: str = "eng",
              timeout: int = 120) -> str:
    """OCR one image (png/jpg/tiff/...) via the tesseract CLI.

    Raises :class:`OCRUnavailableError` with install instructions when
    tesseract is not on PATH. (Not exercised on machines without the
    binary — there is no bundled OCR engine to fall back to.)
    """
    exe = _require_tesseract()
    try:
        proc = subprocess.run(
            [exe, "stdin", "stdout", "-l", lang],
            input=data, capture_output=True, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{name}: OCR timed out after {timeout}s.") from None
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()[:300]
        raise RuntimeError(f"{name}: tesseract failed ({detail or 'no detail'}).")
    return proc.stdout.decode("utf-8", errors="replace").strip()


def ocr_pdf(data: bytes, name: str = "document.pdf", lang: str = "eng",
            timeout: int = 600) -> str:
    """OCR a scanned PDF: rasterize with ``pdftoppm`` (poppler), then
    tesseract each page. Returns markdown-ish text with ``## Page N``
    headings. Raises :class:`OCRUnavailableError` when either external
    tool is missing.
    """
    _require_tesseract()
    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        raise OCRUnavailableError(
            "OCR of PDFs also requires pdftoppm (poppler-utils) to render "
            "pages: `sudo apt install poppler-utils tesseract-ocr` "
            "(Debian/Ubuntu) or `brew install poppler tesseract` (macOS)."
        )
    with tempfile.TemporaryDirectory(prefix="prism-ocr-") as tmp:
        pdf_path = Path(tmp) / "input.pdf"
        pdf_path.write_bytes(data)
        try:
            proc = subprocess.run(
                [pdftoppm, "-png", "-r", "300", "-f", "1",
                 "-l", str(MAX_OCR_PAGES), str(pdf_path), str(Path(tmp) / "page")],
                capture_output=True, timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{name}: PDF rendering timed out.") from None
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", errors="replace").strip()[:300]
            raise RuntimeError(f"{name}: pdftoppm failed ({detail or 'no detail'}).")
        pages = sorted(Path(tmp).glob("page*.png"))
        if not pages:
            raise RuntimeError(f"{name}: no pages could be rendered for OCR.")
        texts = []
        for i, page in enumerate(pages, 1):
            text = ocr_image(page.read_bytes(), f"{name} page {i}", lang=lang)
            if text:
                texts.append(f"## Page {i}\n\n{text}")
        return "\n\n".join(texts)


def looks_like_scanned_pdf(data: bytes) -> bool | None:
    """Heuristic: True if the PDF has (almost) no extractable text and so
    is probably a scan needing OCR, False if it has real text, and None
    when it cannot be determined (optional pypdf missing or the file does
    not parse) — None means "unknown", never a guess.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        reader = PdfReader(io.BytesIO(data))
        if not reader.pages:
            return None
        chars = 0
        for page in reader.pages[:50]:
            chars += len((page.extract_text() or "").strip())
            if chars >= 20:
                return False
        return True
    except Exception:
        return None


# --------------------------------------------------------------------------
# Dispatcher for uploads
# --------------------------------------------------------------------------

def detect_and_ingest(name: str, data: bytes, chunk_words: int = 300,
                      overlap_words: int = 40) -> list[dict]:
    """Ingest one uploaded file of any supported kind -> list of docs.

    ``.zip`` archives are sniffed as Notion export, Confluence export or
    a generic zip of documents. ``.csv`` becomes a rows document, images
    and text-less (scanned) PDFs go through OCR (raising
    :class:`OCRUnavailableError` when tesseract is not installed), and
    txt/md/html/pdf/docx behave exactly like ``app.ingest.ingest_bytes``.
    Empty inputs return ``[]``; unsupported types raise ``ValueError``.
    """
    safe_name = Path(name.replace("\\", "/")).name or "document"
    suffix = Path(safe_name).suffix.lower()
    if suffix == ".zip":
        entries = _read_zip(data, safe_name)
        kind = _sniff_zip(entries)
        if kind == "notion":
            return _notion_docs(entries, chunk_words, overlap_words)
        if kind == "confluence":
            return _confluence_docs(entries, chunk_words, overlap_words)
        return _generic_docs(entries, chunk_words, overlap_words)
    if suffix == ".csv":
        doc = _csv_doc(safe_name, data, "csv", chunk_words, overlap_words)
        return [doc] if doc else []
    if suffix in _IMAGE_SUFFIXES:
        text = ocr_image(data, safe_name)
        _, raw = _sections_from_markdown(text)
        stem = Path(safe_name).stem
        doc = _make_doc(_stem_title(stem), stem, safe_name, "ocr",
                        raw or [("Content", text)], chunk_words, overlap_words)
        return [doc] if doc else []
    if suffix == ".pdf":
        doc = ingest_bytes(safe_name, data, chunk_words, overlap_words)
        if doc is not None:
            return [doc]
        # No extractable text: probably a scan. OCR it, or fail clearly.
        if looks_like_scanned_pdf(data) is False:
            return []
        text = ocr_pdf(data, safe_name)
        _, raw = _sections_from_markdown(text)
        stem = Path(safe_name).stem
        doc = _make_doc(_stem_title(stem), stem, safe_name, "ocr",
                        raw, chunk_words, overlap_words)
        return [doc] if doc else []
    if suffix in (".txt", ".md", ".markdown", ".html", ".htm", ".docx"):
        doc = _ingest_inner(safe_name, data, suffix.lstrip("."),
                            chunk_words, overlap_words)
        return [doc] if doc else []
    raise ValueError(
        f"{safe_name}: unsupported type {suffix or '(none)'}; use txt, md, "
        "html, csv, pdf, docx, an image (OCR), or a .zip export "
        "(Notion / Confluence / documents)."
    )
