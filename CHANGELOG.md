# Changelog

## Unreleased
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
