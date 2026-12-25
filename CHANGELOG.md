# Changelog

## Unreleased
- Security hardening: collection ACLs enforced on every transport
  (HTTP/SSE/late-detail/replay/WebSocket, including session-selected
  collections); registration closed by default in token mode
  (`ALLOW_REGISTRATION` to opt in); sample libraries read-only;
  ownership claimed only at collection creation; `X-Forwarded-For`
  honoured for rate limits only with `TRUST_PROXY=true`; citation
  grounding check now rejects altered numbers and flipped negations.
  Sessions are bound to (identity, collection): reusing a session_id
  as another caller, or on another collection, clears prior claims
  and evidence instead of leaking them via late-detail patching;
  logout/share-revocation clear bound session state; WebSocket auth
  is re-validated per message. Named-collection writes require
  sign-in (anonymous uploads stay ephemeral). Request bodies are
  byte-counted (chunked included), export payloads are typed and
  bounded, parser expansion caps tightened (docx/zip/csv), parsing
  runs off the event loop, pgvector re-ingest deletes stale rows,
  and the console token lives in sessionStorage under a hash-based
  script CSP. 256 tests.
- Per-user accounts & ACLs: register/login, owner-only collections,
  read sharing, anonymous demo unchanged (`ACCOUNTS_PATH` to persist).
- Scale measurements published (BM25 at 5k/25k/100k chunks, measured).
- Incremental indexing API; Notion/Confluence/zip/csv ingest
  (OCR hook requires a tesseract install).
- Cited-answer export as Markdown/PDF; sample-library picker in the
  console; Upload documents button + drop-anywhere upload.
- Redis-shared rate limiting and cross-replica session uploads
  (fake-Redis tested; live staging proof still pending).
- Browser drag-and-drop upload (txt/md/pdf/docx/html): ephemeral
  per-session corpus with strict limits and clear/reset.
- Named collections via CLI and API, optional per-collection tokens.
- docx/html ingest (standard library only).
- Optional pgvector store adapter + schema behind `DATABASE_URL`
  (in-memory index remains the default).
- Demo GIF in README; dependency pins updated (FastAPI 0.168.4,
  uvicorn 0.58.0, pydantic 2.14.4, faiss-cpu 1.16.1,
  sentence-transformers 6.3.0).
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
