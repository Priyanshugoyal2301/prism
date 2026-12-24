"""Ingest your own documents into a prism corpus.

Usage:
    python -m app.ingest <folder-or-file> [--out data/corpus/custom_corpus.json]
                                          [--chunk-words 300] [--overlap-words 40]

Supports .txt, .md/.markdown and .pdf (PDF needs the optional ``pypdf``
package: ``pip install pypdf``). Output is a JSON list in the corpus schema
the server already loads::

    [{"doc_id": "Doc_my_notes", "title": "My Notes",
      "sections": [{"id": "§1", "heading": "Intro", "body": "..."}]}]

Then point the server at it (file or folder both work)::

    CORPUS_PATH=data/corpus/custom_corpus.json uvicorn app.main:app --port 8000
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SUPPORTED = {".txt", ".md", ".markdown", ".pdf"}
MAX_FILE_BYTES = 20 * 1024 * 1024   # per file
MAX_FILES = 1000
MAX_PDF_PAGES = 500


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


def read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError(
            f"{path.name}: PDF support needs the optional pypdf package — "
            "install it with `pip install pypdf`, or convert the PDF to .txt/.md first."
        ) from None
    reader = PdfReader(str(path))
    if len(reader.pages) > MAX_PDF_PAGES:
        raise RuntimeError(f"{path.name}: {len(reader.pages)} pages exceeds the {MAX_PDF_PAGES}-page ingest limit.")
    pages = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## Page {i}\n\n{text}")
    return "\n\n".join(pages)


def ingest_file(path: Path, chunk_words: int, overlap_words: int) -> dict | None:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = read_pdf(path)
        title, raw_sections = None, _sections_from_markdown(text)[1]
    elif suffix in (".md", ".markdown"):
        text = path.read_text(encoding="utf-8", errors="replace")
        title, raw_sections = _sections_from_markdown(text)
    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        title, raw_sections = None, [("Content", text)]
    else:
        return None

    sections = []
    for heading, body in raw_sections:
        for piece in chunk_text(body, chunk_words, overlap_words):
            sections.append(
                {"id": f"§{len(sections) + 1}", "heading": heading, "body": piece}
            )
    if not sections:
        return None
    return {
        "doc_id": f"Doc_{slugify(path.stem)}",
        "title": title or path.stem.replace("_", " ").replace("-", " ").title(),
        "sections": sections,
        "metadata": {"source_file": path.name},
    }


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
        description="Turn a folder of .txt/.md/.pdf files into a prism corpus.",
    )
    ap.add_argument("source", help="Folder (searched recursively) or single file")
    ap.add_argument("--out", default="data/corpus/custom_corpus.json",
                    help="Output corpus JSON (default: %(default)s)")
    ap.add_argument("--chunk-words", type=int, default=300)
    ap.add_argument("--overlap-words", type=int, default=40)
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
        print("error: no readable .txt/.md/.pdf documents found", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    chunks = sum(len(d["sections"]) for d in docs)
    print(f"\nWrote {len(docs)} documents / {chunks} chunks -> {out}")
    print("Serve them with:")
    print(f"  CORPUS_PATH={out} uvicorn app.main:app --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
