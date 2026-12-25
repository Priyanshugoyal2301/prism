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
- [x] **Citation grounding check** — existence, number/negation and support checks on every claim;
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
- [x] **Test suite** — 232 tests (`pytest -q`)

## Next

- [x] **Per-user accounts & document ACLs** — register/login
  (`/auth/*`, PBKDF2-hashed passwords, hashed session tokens), collections
  claimed by their creator are owner-only by default, with read sharing
  and optional public visibility; anonymous demo mode is unchanged
  (see [security.md](security.md)). Set `ACCOUNTS_PATH` to persist
  accounts across restarts — the default store is in-memory, and a
  free-tier filesystem is ephemeral either way.
- [x] **Scale measurements** — measured BM25 latency/memory at
  5k / 25k / 100k chunks in [scaling.md](scaling.md)
  (`bench/scale.py`, raw output in `bench/scale_results.json`).
  Headline: query p50 ≈ 7.7 / 52.7 / 202 ms and peak RSS ≈
  193 MiB / 749 MiB / 2.8 GiB — BM25 scoring is linear in chunk count,
  so plan RAM and replicas from those numbers, not from demo scale.
- [x] **Hosted playground sample corpora** — console picker with three
  clearly-labelled demo-document libraries (company handbook, research
  papers, legal policies). Honest limit: sample corpora cannot remove
  the free-tier cold-start wait on a sleeping instance.

## Later

- [ ] **pgvector at scale, proven** — adapter, schema and mocked tests
  ship today (`DATABASE_URL`); load-test past ~50k chunks and wire dense
  queries through it in multi-instance deployments
- [x] **More ingest formats** — Notion export (md/html pages + CSV
  databases) and Confluence export (HTML pages / entities.xml) zip
  ingestion with path-traversal and zip-bomb guards. OCR for scans is
  wired as an optional hook that requires a `tesseract` install
  (`apt install tesseract-ocr`); without it, image/scanned uploads fail
  with install instructions instead of silently returning nothing.
  OCR is implemented but not yet verified on a machine with tesseract.
- [x] **Per-user collections** — real accounts on top of named
  collections + token scoping (see Next, above)
- [x] **Incremental indexing** — add/update/delete documents in a
  collection live (`PUT/DELETE/GET /collections/{name}/documents`);
  only that collection's BM25 is rebuilt, no restart or source
  re-ingest. pgvector rows still join on the next `--to-db` ingest.
- [x] **Answer export** — cited answers as Markdown/PDF
  (`POST /export`, console buttons). PDF is stdlib-generated with a
  core font: Latin-1 text is exact, other scripts are transliterated
  or shown as `?` — Markdown is the lossless export.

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
- [x] Shared rate limiting + cross-replica ephemeral uploads in code:
  with `REDIS_URL` set, rate-limit counters and session upload
  documents live in Redis (fake-Redis tested); in-memory fallback
  otherwise. Session *selection* is still per-process — ask with an
  explicit collection or keep sessions sticky.
- [ ] Live staging proof: Postgres/Redis/cluster load test at 50k+ chunks
  against real services. Blocked on this build machine (no Docker,
  Postgres, or Redis available); the adapter, schema, and fake-backed
  tests ship, the live numbers do not exist yet.
