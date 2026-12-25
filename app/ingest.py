"""Ingest your own documents into a prism corpus.

Usage:
    python -m app.ingest <folder-or-file> [--out data/corpus/custom_corpus.json]
                                          [--chunk-words 300] [--overlap-words 40]

Supports .txt, .md/.markdown, .pdf (optional ``pypdf``), .docx and .html
(the last two with the standard library only). Output is a JSON list in the corpus schema
the server already loads::

    [{"doc_id": "Doc_my_notes", "title": "My Notes",
      "sections": [{"id": "§1", "heading": "Intro", "body": "..."}]}]

Then point the server at it (file or folder both work)::

    CORPUS_PATH=data/corpus/custom_corpus.json uvicorn app.main:app --port 8000
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from html.parser import HTMLParser
from xml.etree import ElementTree
import re
import sys
from pathlib import Path

SUPPORTED = {".txt", ".md", ".markdown", ".pdf", ".docx", ".html", ".htm"}
MAX_FILE_BYTES = 20 * 1024 * 1024   # per file
MAX_FILES = 1000
MAX_PDF_PAGES = 500
# DOCX guards: document.xml is the only member parsed, and it is parsed
# streaming (iterparse) under a hard size cap — a small .docx must not
# expand into hundreds of MB of XML tree in memory.
MAX_DOCX_MEMBERS = 500
MAX_DOCX_TOTAL_BYTES = 10 * 1024 * 1024
MAX_DOCX_XML_BYTES = 5 * 1024 * 1024
MAX_EXTRACTED_CHARS = 2_000_000


def slugify(stem: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    return slug or "document"


def chunk_text(text: str, chunk_words: int = 300, overlap_words: int = 40) -> list[str]:
    """Split text into word chunks with overlap, preferring paragraph breaks."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            chunks.append(" ".join(current))

    for para in paragraphs:
        words = para.split()
        if len(current) + len(words) <= chunk_words:
            current.extend(words)
            continue
        flush()
        if len(words) <= chunk_words:
            current = (current[-overlap_words:] if overlap_words else []) + words
            # Overlap + paragraph can exceed the budget; trim from the front.
            current = current[-chunk_words:]
        else:
            step = max(1, chunk_words - overlap_words)
            for i in range(0, len(words), step):
                piece = words[i : i + chunk_words]
                if piece:
                    chunks.append(" ".join(piece))
                if i + chunk_words >= len(words):
                    break
            current = []
    flush()
    return chunks


def _sections_from_markdown(text: str) -> tuple[str | None, list[tuple[str, str]]]:
    title = None
    m = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    if m:
        title = m.group(1).strip()
    parts = re.split(r"^(#{1,3}\s+.+)$", text, flags=re.MULTILINE)
    sections: list[tuple[str, str]] = []
    heading, body = "Introduction", []
    for part in parts:
        if re.match(r"^#{1,3}\s+", part):
            if "".join(body).strip():
                sections.append((heading, "\n".join(body).strip()))
            heading = re.sub(r"^#+\s+", "", part).strip()
            body = []
        else:
            body.append(part)
    if "".join(body).strip():
        sections.append((heading, "\n".join(body).strip()))
    return title, sections


def read_pdf(path: Path, data: bytes | None = None) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError(
            f"{path.name}: PDF support needs the optional pypdf package — "
            "install it with `pip install pypdf`, or convert the PDF to .txt/.md first."
        ) from None
    try:
        reader = PdfReader(io.BytesIO(data) if data is not None else str(path))
        n_pages = len(reader.pages)
    except Exception as e:
        raise RuntimeError(f"{path.name}: could not parse PDF ({type(e).__name__}).") from None
    if n_pages > MAX_PDF_PAGES:
        raise RuntimeError(f"{path.name}: {n_pages} pages exceeds the {MAX_PDF_PAGES}-page ingest limit.")
    pages = []
    total_chars = 0
    for i, page in enumerate(reader.pages, 1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            continue  # one broken page must not kill the document
        total_chars += len(text)
        if total_chars > MAX_EXTRACTED_CHARS:
            raise RuntimeError(f"{path.name}: extracted text exceeds the ingest size limit.")
        if text:
            pages.append(f"## Page {i}\n\n{text}")
    return "\n\n".join(pages)


class _HTMLText(HTMLParser):
    """Extract title/headings/paragraphs; scripts and styles are dropped."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title=None; self.blocks=[]; self._tag=None; self._buf=[]; self._skip=0
    def handle_starttag(self, tag, attrs):
        if tag in ("script","style","noscript"): self._skip+=1
        elif tag in ("title","h1","h2","h3","p","li","blockquote","pre","td","th"):
            self._tag=tag; self._buf=[]
        elif tag=="br" and self._tag: self._buf.append(" ")
    def handle_endtag(self, tag):
        if tag in ("script","style","noscript"):
            self._skip=max(0,self._skip-1); return
        if tag==self._tag:
            text=re.sub(r"\s+"," ","".join(self._buf)).strip()
            if text:
                if tag=="title": self.title=text
                elif tag in ("h1","h2","h3"): self.blocks.append(f"## {text}")
                else: self.blocks.append(text)
            self._tag=None; self._buf=[]
    def handle_data(self, data):
        if not self._skip and self._tag: self._buf.append(data)

def read_html(data: bytes) -> tuple[str | None, str]:
    parser=_HTMLText(); parser.feed(data.decode("utf-8",errors="replace")); parser.close()
    return parser.title, "\n\n".join(parser.blocks)

def read_docx(data: bytes, name: str = "document.docx") -> tuple[str | None, str]:
    """DOCX is a zip of XML; stream-parse word/document.xml (stdlib only).

    Guards: member count, total uncompressed size, a hard cap on
    document.xml itself, DTD/entity refusal, and iterparse with element
    clearing so peak memory tracks paragraph size, not document size.
    """
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise RuntimeError(f"{name}: not a valid .docx file.") from None
    infos = zf.infolist()
    if len(infos) > MAX_DOCX_MEMBERS or \
            sum(i.file_size for i in infos) > MAX_DOCX_TOTAL_BYTES:
        raise RuntimeError(f"{name}: .docx archive too large to ingest safely.")
    try:
        info = zf.getinfo("word/document.xml")
    except KeyError:
        raise RuntimeError(f"{name}: .docx has no word/document.xml.") from None
    if info.file_size > MAX_DOCX_XML_BYTES:
        raise RuntimeError(
            f"{name}: .docx document.xml is {info.file_size // (1024*1024)} MB, "
            f"over the {MAX_DOCX_XML_BYTES // (1024*1024)} MB ingest limit.")
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    title = None
    blocks: list[str] = []
    total_chars = 0
    try:
        with zf.open(info) as fh:
            head = fh.read(4096)
            if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
                raise RuntimeError(f"{name}: .docx with DTD/entities is refused.")
            stream = io.BytesIO(head)
            # Chain the sniffed head back in front of the remaining stream.
            class _Chained(io.RawIOBase):
                def readable(self): return True
                def readinto(self, b):
                    chunk = stream.read(len(b)) or fh.read(len(b))
                    b[:len(chunk)] = chunk
                    return len(chunk)
            for _event, para in ElementTree.iterparse(
                    io.BufferedReader(_Chained()), events=("end",)):
                if para.tag != f"{ns}p":
                    continue
                style = ""
                ppr = para.find(f"{ns}pPr")
                if ppr is not None:
                    st = ppr.find(f"{ns}pStyle")
                    if st is not None:
                        style = st.get(f"{ns}val", "") or ""
                text = "".join(n.text or "" for n in para.iter(f"{ns}t")).strip()
                para.clear()
                if not text:
                    continue
                total_chars += len(text)
                if total_chars > MAX_EXTRACTED_CHARS:
                    raise RuntimeError(
                        f"{name}: extracted text exceeds the ingest size limit.")
                if style.lower().startswith(("heading", "title")):
                    if title is None:
                        title = text
                    blocks.append(f"## {text}")
                else:
                    blocks.append(text)
    except ElementTree.ParseError:
        raise RuntimeError(f"{name}: .docx document.xml is not valid XML.") from None
    except (zipfile.BadZipFile, RuntimeError, OSError) as e:
        if isinstance(e, RuntimeError) and "ingest" in str(e) or "refused" in str(e):
            raise
        raise RuntimeError(f"{name}: could not read .docx ({type(e).__name__}).") from None
    return title, "\n\n".join(blocks)


def ingest_bytes(name: str, data: bytes, chunk_words: int = 300, overlap_words: int = 40) -> dict | None:
    """Ingest one uploaded/in-memory file. Filename is never used as a path."""
    safe_name=Path(name.replace("\\","/")).name or "document"
    suffix=Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED:
        raise RuntimeError(f"{safe_name}: unsupported type {suffix or '(none)'}; use txt, md, pdf, docx or html.")
    if suffix==".pdf":
        text=read_pdf(Path(safe_name), data); title,raw=_sections_from_markdown(text)
    elif suffix==".docx":
        title,text=read_docx(data,safe_name); _,raw=_sections_from_markdown(text)
    elif suffix in (".html",".htm"):
        title,text=read_html(data); _,raw=_sections_from_markdown(text)
    elif suffix in (".md",".markdown"):
        title,raw=_sections_from_markdown(data.decode("utf-8",errors="replace"))
    else:
        title,raw=None,[("Content",data.decode("utf-8",errors="replace"))]
    sections=[]
    for heading,body in raw:
        for piece in chunk_text(body,chunk_words,overlap_words):
            sections.append({"id":f"§{len(sections)+1}","heading":heading,"body":piece})
    if not sections: return None
    stem=Path(safe_name).stem
    return {"doc_id":f"Doc_{slugify(stem)}","title":title or stem.replace("_"," ").replace("-"," ").title(),
            "sections":sections,"metadata":{"source_file":safe_name}}


def ingest_file(path: Path, chunk_words: int, overlap_words: int) -> dict | None:
    if path.suffix.lower() not in SUPPORTED:
        return None
    return ingest_bytes(path.name, path.read_bytes(), chunk_words, overlap_words)


def ingest_path(source: Path, chunk_words: int = 300, overlap_words: int = 40) -> list[dict]:
    if not source.exists():
        raise FileNotFoundError(f"No such file or folder: {source}")
    if source.is_file():
        files = [source]
    else:
        root = source.resolve()
        files = sorted(
            p for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED
            and not p.is_symlink() and root in p.resolve().parents
        )
    if len(files) > MAX_FILES:
        raise RuntimeError(f"{len(files)} files exceeds the {MAX_FILES}-file ingest limit.")
    for f in files:
        if f.stat().st_size > MAX_FILE_BYTES:
            raise RuntimeError(f"{f.name}: larger than the {MAX_FILE_BYTES // (1024*1024)} MB per-file ingest limit.")
    docs, seen = [], {}
    for f in files:
        doc = ingest_file(f, chunk_words, overlap_words)
        if doc is None:
            print(f"  skipped (empty/unsupported): {f.name}")
            continue
        # Keep doc_ids unique when two folders contain same-named files.
        base = doc["doc_id"]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            doc["doc_id"] = f"{base}_{seen[base]}"
        docs.append(doc)
        print(f"  {f.name} -> {doc['doc_id']} ({len(doc['sections'])} chunks)")
    return docs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m app.ingest",
        description="Turn a folder of .txt/.md/.pdf/.docx/.html files into a prism corpus.",
    )
    ap.add_argument("source", help="Folder (searched recursively) or single file")
    ap.add_argument("--out", default="data/corpus/custom_corpus.json",
                    help="Output corpus JSON (default: %(default)s)")
    ap.add_argument("--chunk-words", type=int, default=300)
    ap.add_argument("--overlap-words", type=int, default=40)
    ap.add_argument("--collection", default=None, help="Write as named collection data/collections/<name>.json")
    ap.add_argument("--to-db", action="store_true",
                    help="Also upsert chunks+embeddings into pgvector (DATABASE_URL)")
    args = ap.parse_args(argv)
    if not (50 <= args.chunk_words <= 2000) or args.overlap_words < 0:
        ap.error("--chunk-words must be 50-2000 and --overlap-words >= 0")
    if args.overlap_words >= args.chunk_words:
        ap.error("--overlap-words must be smaller than --chunk-words")
    try:
        docs = ingest_path(Path(args.source), args.chunk_words, args.overlap_words)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not docs:
        print("error: no readable documents found (txt/md/pdf/docx/html)", file=sys.stderr)
        return 1
    out = Path("data/collections") / f"{args.collection}.json" if args.collection else Path(args.out)
    if args.collection and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.collection):
        ap.error("--collection must be 1-64 chars: letters, digits, - or _")
    if args.to_db:
        from app.retrieval.pgvector import ingest_to_db
        try:
            n = ingest_to_db(docs, collection=args.collection or "default")
        except Exception as e:
            print(f"error: pgvector ingest failed: {e}", file=sys.stderr)
            return 1
        print(f"Upserted {n} chunks into pgvector collection "
              f"'{args.collection or 'default'}'")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    chunks = sum(len(d["sections"]) for d in docs)
    print(f"\nWrote {len(docs)} documents / {chunks} chunks -> {out}")
    print("Serve them with:")
    print(f"  CORPUS_PATH={out} uvicorn app.main:app --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
