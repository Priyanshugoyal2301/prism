# Roadmap

Where prism is, where it's going, and — just as important — what it
deliberately isn't trying to be. Items move when they're measured and
tested, not when they're demoed once.

## Done

- [x] **Streaming live retrieval** — retrieval controller decides
  wait/retrieve/suppress per transcript chunk, so search starts while
  you're still speaking
- [x] **Live voice console** — speak, watch document cards and citations
  arrive mid-sentence, hear the cited answer
- [x] **Parallel decomposition** — compound questions split into orthogonal
  sub-queries searched concurrently
- [x] **Hybrid retrieval** — BM25 always; BGE-small + FAISS dense search
  auto-enabled when installed; Reciprocal Rank Fusion
- [x] **Verified citations** — existence + support checks on every claim;
  invented document IDs rejected
- [x] **Late-detail patching** — corrections patch only affected claims,
  with a v1 → v2 diff
- [x] **Transport fallbacks** — WebSocket → SSE → HTTP, with visible
  diagnostics
- [x] **Own-documents ingestion** — `python -m app.ingest` for
  `.txt` / `.md` / `.pdf` / `.docx` / `.html`, headings as citable sections
- [x] **Browser document upload** — drag-and-drop into the console;
  ephemeral per-session corpus, strict size/type limits, clear/reset
- [x] **Named collections** — CLI (`--collection`, `app.collections`) and
  API create/list/select, optional per-collection token scoping
- [x] **Demo GIF** — animated walkthrough in the README
- [x] **Zero-key mode** — full pipeline rules-only; LLM synthesis optional
  (OpenAI-compatible or Gemini)
- [x] **One-command deploy** — Docker Compose + Render free-tier blueprint,
  slim BM25-only image for 512 MB instances
- [x] **Telemetry & metrics** — per-stage structured events, `/metrics`
  aggregates, replayable scenarios, latency benchmark
- [x] **Test suite** — 100 tests (`pytest -q`)

## Next

- [ ] **Per-user accounts & document ACLs** — token auth and rate limiting
  are enforced today; multi-user collections need real accounts
  (see [security.md](security.md))
- [ ] **Scale measurements** — published latency/memory numbers at
  5k / 25k / 100k chunks, so sizing guidance is measured, not guessed
- [ ] **Hosted playground** — try prism on sample corpora
  without the free-tier wake-up wait

## Later

- [ ] **pgvector at scale, proven** — adapter, schema and mocked tests
  ship today (`DATABASE_URL`); load-test past ~50k chunks and wire dense
  queries through it in multi-instance deployments
- [ ] **More ingest formats** — Notion/Confluence exports, OCR for scans
- [ ] **Per-user collections** — real accounts on top of today's
  named collections + token scoping
- [ ] **Incremental indexing** — add or update documents without a full
  re-ingest and restart
- [ ] **Answer export** — cited answers as Markdown/PDF with source links

## Deliberately not planned

- **A hosted SaaS where your documents live on someone else's server.**
  prism's point is that your corpus stays yours; the demo exists to try
  the interaction, not to collect documents.
- **Uncited "chat with your docs" mode.** If a claim can't be traced to a
  chunk, prism flags or drops it. That constraint is the product.
- **A heavy frontend build pipeline.** The console is one HTML file with no
  build step, so it stays easy to audit, fork and embed.

## Suggesting changes

Open a feature request with the
[issue template](https://github.com/Priyanshugoyal2301/prism/issues/new/choose)
— especially if you've hit a real limit (corpus size, format, latency) with
your own documents. Measured pain reports move items up this list faster
than anything else.


## Production layer (done in code, staging pending)

- [x] pgvector fully wired: ingest `--to-db`, dense kNN + FTS leg,
  pooling, collection-scoped SQL, init/ping/count CLI
- [x] Redis sessions + TTL query cache (in-memory default)
- [x] Per-collection API keys (scopes, expiry, hashed), audit log
- [x] Prometheus `/metrics`, `/ready`, JSON logging, graceful shutdown
- [x] docker-compose.prod.yml, k8s manifests, load test script
- [ ] Live staging proof: Postgres/Redis/cluster load test at 50k+ chunks,
  shared rate limiting, ephemeral uploads across replicas
