# Changelog

## Unreleased
- Browser drag-and-drop upload (txt/md/pdf/docx/html): ephemeral
  per-session corpus with strict limits and clear/reset.
- Named collections via CLI and API, optional per-collection tokens.
- docx/html ingest (standard library only).
- Optional pgvector store adapter + schema behind `DATABASE_URL`
  (in-memory index remains the default).
- Demo GIF in README; dependency pins updated (FastAPI 0.168.4,
  uvicorn 0.58.0, pydantic 2.14.4, faiss-cpu 1.16.1,
  sentence-transformers 6.3.0); 100 tests.
- Own-documents ingestion: `python -m app.ingest <folder>` for .txt/.md/.pdf,
  `sample_docs/` examples, `CORPUS_PATH` accepts a file or folder.
- README rewritten with animated hero/architecture diagrams and quickstarts.
- Open-source kit: contributing guide, issue/PR templates, Makefile.

## 0.1.0
- Streaming live RAG console: voice/text chunks, retrieval controller,
  parallel decomposition, BM25 + BGE/FAISS hybrid retrieval with RRF,
  citation verification, late-detail answer patching (v1 → v2 diff).
- Transport layers: WebSocket → SSE → HTTP fallback with diagnostics.
- Bundled 216-document / 642-chunk demo knowledge base; rules-only mode
  with no LLM key; Docker and free-tier deploy config.
