<p align="center"><img src="docs/assets/hero.svg" alt="prism — speak, the beam splits to your documents, a cited answer comes back" width="960"></p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-green"></a>
  <img alt="262 tests" src="https://img.shields.io/badge/tests-261%20passing-brightgreen">
  <img alt="No API key required" src="https://img.shields.io/badge/API%20key-not%20required-orange">
  <a href="https://prism-rag.onrender.com"><img alt="Live demo" src="https://img.shields.io/badge/demo-live-blueviolet"></a>
  <a href="CONTRIBUTING.md"><img alt="PRs welcome" src="https://img.shields.io/badge/PRs-welcome-ff69b4"></a>
</p>

# prism — talk to your documents, get cited answers

**prism is a streaming live RAG engine.** Point it at a folder of your own
documents (`.txt`, `.md`, `.pdf`, `.docx`, `.html`) — or drag-and-drop
them straight into the console — then ask by voice or text. Retrieval starts
*while you are still speaking*, compound questions split into parallel
searches, and every claim in the answer carries a citation you can check —
`Your doc · Section 2`, not a made-up source.

- **Live demo:** https://prism-rag.onrender.com — free tier, so the first
  load may take ~50 s to wake. A 216-document / 642-chunk demo knowledge
  base is loaded; no sign-up, no API key.
- **No LLM key needed.** Without one, prism runs fully rules-only with
  extractive, cited answers. Add a key only if you want LLM-written prose.
- **Your documents stay yours.** Self-host with one Docker command; the
  corpus is a local JSON file you generate.

<p align="center"><img src="docs/assets/demo.gif" alt="Demo: you speak, prism finds sources before you finish, a cited answer lands, adding a detail patches only the affected lines" width="860"></p>

> **Topics:** `rag` · `retrieval-augmented-generation` · `voice-search` ·
> `streaming` · `bm25` · `faiss` · `fastapi` · `websocket` · `citations` ·
> `document-qa` · `python`

## Table of contents

- [Why prism](#why-prism)
- [Features](#features)
- [Quickstart](#quickstart)
  - [Docker](#option-a--docker-one-command)
  - [Local (demo corpus)](#option-b--local-demo-corpus)
  - [Your own documents in 3 steps](#option-c--your-own-documents-in-3-steps)
- [Voice, live](#voice-live)
- [Your documents, in the browser](#your-documents-in-the-browser)
- [Collections & scale](#collections--scale)
- [How it works](#how-it-works)
- [Honest numbers](#honest-numbers)
- [API](#api)
- [Configuration](#configuration)
- [Security](#security)
- [Documentation](#documentation)
- [FAQ](#faq)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

---

## Why prism

Most document chatbots wait for you to finish typing, run one search, and
ask you to trust the paragraph. Keyword search is instant but hands you a
pile of links to read yourself. prism is built for the moment in between —
you are mid-question, the question has two parts, and you need an answer you
can verify:

| | Plain RAG chatbot | Keyword search | **prism** |
|---|---|---|---|
| When retrieval starts | After you hit send | As you type | **While you are still speaking** |
| Compound questions | One blended search | One query string | **Split into parallel sub-queries**, each searched separately |
| Citations | Sometimes, often unverified | The result list itself | **Every claim cited**, then put through a lexical grounding check against its source chunk (invented document IDs, altered numbers and flipped negations are rejected) |
| You add a late detail | Restart the whole turn | Re-type the search | **Only the affected claim is patched**, with a visible v1 → v2 diff |
| Needs an LLM API key | Usually | No | **No** — rules-only mode is fully functional |
| If WebSocket is blocked | Chat breaks | n/a | **Falls back WebSocket → SSE → HTTP** automatically |
| Your documents | Uploaded to a vendor | Indexed by a vendor | **Local folder → local corpus file**, self-hosted |

## Features

| Feature | What it means for you |
|---|---|
| 🎙️ **Live voice retrieval** | Tap **Speak** once and keep talking. Document cards and citations appear mid-sentence — there is no send step. Pause, and the final cited answer lands. |
| 🔀 **Parallel decomposition** | "What is the late fee *and* when does the bakery open?" becomes two searches run at the same time, not one muddled query. |
| 📌 **Citation grounding check** | Each claim is checked against the chunk it cites (lexical grounding: invented IDs, altered numbers, flipped negations fail). Unsupported claims are dropped or flagged uncertain; a citation to a document that does not exist can never pass. |
| ✏️ **Late-detail patching** | "Actually, 45 people, vegetarian only" patches only the affected claim and shows the diff — no full restart. |
| 🔍 **Hybrid retrieval** | BM25 keyword search always on; dense search (BGE-small embeddings + FAISS) joins automatically when installed, fused with Reciprocal Rank Fusion. |
| 📂 **Bring your own documents** | Drag-and-drop into the console, or `python -m app.ingest my_docs/` for `.txt` / `.md` / `.pdf` / `.docx` / `.html`, headings kept as citable sections. |
| 🗂️ **Collections** | Named corpora (`--collection handbook`) selectable per session, with optional per-collection tokens; browser uploads stay ephemeral to your session. |
| 🔑 **Zero-key mode** | No LLM key → extractive, rules-only answers with the same citations. With a key (OpenAI-compatible or Gemini) you get LLM synthesis on top. |
| 🛟 **Transport fallbacks** | WebSocket → Server-Sent Events → plain HTTP. Proxies and extensions that block socket upgrades don't kill the demo; a diagnostics line shows which transport carried your answer. |
| 📊 **Telemetry & metrics** | Every pipeline stage emits a structured event; `GET /metrics` aggregates turns, latency, cache hits and citation violations. |
| 🐳 **One-command deploy** | Docker Compose locally, a Render blueprint (`render.yaml`) for free-tier hosting, slim BM25-only image that fits 512 MB RAM. |

## Quickstart

### Option A — Docker (one command)

```bash
git clone https://github.com/Priyanshugoyal2301/prism.git
cd prism
docker compose up --build
# open http://localhost:8000
```

### Option B — local, demo corpus

Requires Python 3.11+.

```bash
git clone https://github.com/Priyanshugoyal2301/prism.git
cd prism
python -m venv .venv && source .venv/bin/activate
pip install fastapi "uvicorn[standard]" websockets pydantic pydantic-settings \
            rank-bm25 numpy httpx structlog
uvicorn app.main:app --port 8000
# open http://localhost:8000 — the 216-document demo corpus loads automatically
```

That install is the slim BM25-only path. For dense retrieval too (BGE-small
+ FAISS, needs more RAM), use `pip install -r requirements.lock` instead —
prism detects the packages and enables hybrid search automatically.

### Option C — your own documents in 3 steps

```bash
# 1. Ingest a folder (try the bundled samples first; add `pip install pypdf` for PDFs)
python -m app.ingest sample_docs/
#    -> writes data/corpus/custom_corpus.json

# 2. Serve your corpus instead of the demo one
CORPUS_PATH=data/corpus/custom_corpus.json uvicorn app.main:app --port 8000

# 3. Open http://localhost:8000, tap Speak (Chrome/Edge) or type, and ask:
#    "What is the late fee at the library and when does the bakery open?"
```

Swap `sample_docs/` for your own folder — handbooks, policy PDFs, course
notes, a wiki export. Ingestion searches recursively, chunks with overlap
(300 words / 40 overlap by default; `--chunk-words` / `--overlap-words` to
tune, `--out` to change the output path) and keeps Markdown/PDF headings as
citable sections. `CORPUS_PATH` accepts a corpus file *or* a folder of
corpus JSON files. Full details: [docs/how-it-works.md](docs/how-it-works.md#ingesting-your-own-documents).

Prefer `make`? `make run`, `make ingest DOCS=my_folder`, `make demo`,
`make test`, `make bench`, `make docker` all work.

## Voice, live

1. Open the console and tap **Speak** (Chrome or Edge — voice uses the
   browser's built-in speech recognition; no audio is uploaded to prism —
   but note the browser's speech service itself may send audio to its
   vendor, e.g. Google in Chrome or Microsoft in Edge, under that
   browser's privacy policy).
2. Keep talking. As words settle, prism decides the question is
   retrievable and document cards with citations appear **mid-sentence**.
3. Pause. The final answer lands with citations, read aloud if you enable
   voice output.
4. Add a correction out loud or in the late-detail box — only the affected
   claim changes, with a v1 → v2 diff.

No microphone or an unsupported browser? Typing works identically; the same
pipeline streams over the same transports.

## Your documents, in the browser

Open the console and **drag files onto the dropzone** (or click to choose):
`.txt`, `.md`, `.pdf`, `.docx`, `.html`, up to 10 files / 2 MB each. They are
parsed and indexed in memory as an **ephemeral corpus for your session
only** — other visitors keep searching the demo corpus, nothing is written
to disk, and **Clear my documents** drops them instantly. Then ask by voice
or text; answers cite your files. On a token-protected deployment the same
`APP_API_TOKEN` gates uploads.

## Collections & scale

Named corpora for teams and topics:

```bash
python -m app.ingest handbook_docs/ --collection handbook   # data/collections/handbook.json
python -m app.collections list
# restart the server; clients select per session:
curl -s localhost:8000/collections/select -H 'Content-Type: application/json' \
  -d '{"session_id": "<uuid>", "collection": "handbook"}'
```

Or create/select over the API (`GET/POST /collections`,
`POST /collections/select`, `collection` field on `/ask`). Optional
per-collection shared secrets via `COLLECTION_TOKENS=handbook:<token>`
(the admin `APP_API_TOKEN` always works). This is shared-secret scoping; per-user accounts with
owner-only collections and sharing are also built in (sign in from the
console, `ACCOUNTS_PATH` to persist) — see [docs/security.md](docs/security.md).

## Production deployment

For a company/team deploy (Postgres + pgvector, Redis sessions, API keys):

```bash
cp .env.example .env   # set POSTGRES_PASSWORD, REDIS_PASSWORD, APP_API_TOKEN, CORS_ORIGINS
docker compose -f docker-compose.prod.yml up -d --build
python -m app.retrieval.pgvector init
python -m app.ingest my_docs/ --collection handbook --to-db
python -m app.apikeys create --name acme --collections handbook
```

What that gives you: dense retrieval routed through **pgvector** (HNSW
kNN + Postgres full-text leg, pooled connections, collection-scoped
SQL), **Redis-backed sessions + query cache** so replicas share state,
per-collection **API keys** with scopes/expiry (hashed at rest),
structured JSON logs, Prometheus `/metrics`, `/ready` vs `/health`,
privacy-safe opt-in audit log, graceful shutdown, index warmup, and
Kubernetes manifests in `k8s/`. Guides: [docs/production.md](docs/production.md),
[docs/scaling.md](docs/scaling.md).

Honest status: the production layer was staging-proven locally on
2026-12-27 against real Postgres 16 + pgvector 0.6 and Redis 7
(`bench/staging_proof.py --chunks 50000`, raw numbers in
`bench/staging_results.json`): demo corpus ingested into pgvector with
expected dense/FTS top hits, collection isolation and delete-stale
verified live, 50,000 generated load-test chunks queried at dense kNN
p50 3.27 ms / p95 27.71 ms and FTS p50 95.93 ms / p95 131.86 ms
(single local machine; ingest 18.9 chunks/s, CPU-embedding-bound), and
two Redis-backed replicas sharing one rate limit and session uploads.
No Kubernetes cluster has been tested, and CI still uses fake DB/Redis
layers — stage it on your own infrastructure before real traffic.
Unset `DATABASE_URL`/`REDIS_URL` and prism is the in-memory demo again.

## How it works

<p align="center"><img src="docs/assets/architecture.svg" alt="prism architecture: transcript stream → retrieval controller → decomposer → hybrid retrieval → verified synthesis" width="960"></p>

1. **Retrieval controller** watches the incoming transcript and decides
   *wait / retrieve / don't retrieve* — so prism searches early without
   thrashing on half-formed words, and stays quiet for "make it a table"
   style requests that need no new evidence.
2. **Decomposer** splits a compound question into up to 4 orthogonal
   sub-queries, carrying shared context (place, date, headcount) into each.
3. **Hybrid retrieval** searches every sub-query in parallel: BM25 always,
   plus BGE-small + FAISS dense search when installed, fused by Reciprocal
   Rank Fusion (k = 60).
4. **Grounded synthesis** composes one answer from the evidence — LLM-written
   if a key is set, extractive if not.
5. **Citation grounding check** — a deterministic lexical check of every
   claim against its cited chunk before you see it: invented document IDs,
   numbers that do not appear in the source, and flipped negations fail;
   claims that fail are removed or flagged uncertain. It is a grounding
   check, not proof the claim is true.
6. **Late details** re-run only the affected sub-query and patch the answer,
   showing exactly what changed.

Deep dive: [docs/how-it-works.md](docs/how-it-works.md).

### Honest numbers

Measured on the bundled demo corpus (216 documents / 642 chunks, BM25-only
as deployed on the free tier, cache-cold, 12 queries × 50 rounds,
`bench/latency.py`): **BM25 p50 0.68 ms / p95 0.98 ms** at 642 chunks.
(Hybrid dense latency has not been measured with the BGE model loaded,
so no hybrid number is claimed.) Offline replay of the bundled scenarios completes in
**~160 ms end-to-end** (rules-only, n = 3 scenarios). Retrieval is not the
bottleneck — network and free-tier cold-start wake (~50 s) are. These are
small-corpus numbers; latency at larger corpus sizes is on the
[roadmap](docs/roadmap.md) to measure, not a number we guess at.

## API

Interactive docs at `GET /api/docs` (OpenAPI) on any running instance.

| Endpoint | Purpose |
|---|---|
| `GET /` | Live console (voice + text UI) |
| `GET /health` | Status, rules-only mode, corpus loaded, chunk count, version |
| `POST /ask` | One question → cited answer (JSON) |
| `GET` / `POST /ask/stream` | Same, streamed as Server-Sent Events |
| `POST /ask/late` | Late detail → patched answer + v1 → v2 diff |
| `GET` / `POST /ask/late/stream` | Late detail, streamed as SSE |
| `WS /ws/stream/{session_id}` | Streaming transcript chunks in, pipeline events out |
| `POST /replay` | Replay a bundled scenario (or inline chunks) through the pipeline |
| `GET /scenarios` | List bundled replay scenarios |
| `GET /metrics` | Aggregate turns, latency, cache-hit rate, citation violations |
| `POST /upload` | Index browser-uploaded files for this session (or a named collection) |
| `POST /upload/clear` | Drop this session's uploaded documents |
| `GET` / `POST /collections` | List / create named collections |
| `POST /collections/select` | Select a collection for a session |
| `POST /session/{session_id}/reset` | Clear a session's state |
| `GET /session/{session_id}/state` | Session state (debug only — requires `DEBUG_ADMIN=true`) |

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "What is the late fee at the library and when does the bakery open?"}'
```

Questions and late details are capped at 2,000 characters; `session_id`,
when supplied, must be a UUID.

## Configuration

Copy `.env.example` to `.env` and edit. Everything has a working default —
an empty `.env` runs the demo in rules-only mode. The ones you will
actually touch:

| Variable | Default | What it does |
|---|---|---|
| `CORPUS_PATH` | `data/corpus` | Corpus file or folder to serve |
| `COLLECTIONS_DIR` | `data/collections` | Named collections loaded at startup |
| `COLLECTION_TOKENS` | _(blank)_ | Optional `name:token,...` per-collection secrets |
| `DATABASE_URL` | _(blank)_ | Optional pgvector store; blank = in-memory index |
| `LLM_API_KEY` | _(blank)_ | Blank = rules-only extractive answers |
| `LLM_PROVIDER` | `openai` | `openai` (any OpenAI-compatible base URL) or `gemini` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Point at Groq, Ollama, etc. for other providers |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense retrieval model |
| `TOP_K_RETRIEVAL` / `TOP_K_RERANK` | `20` / `4` | Candidates fetched / kept per sub-query |
| `CORS_ORIGINS` | demo + localhost | Comma-separated allowed browser origins |
| `LOG_TEXT` | `false` | Log transcript text (local debug only — keep off in production) |

Full reference for every variable: [docs/configuration.md](docs/configuration.md).

## Security

prism is designed to be safe to run on your own machine or behind your own
proxy: no secrets in the repo (keys live in a git-ignored `.env`), the citation
grounding check rejects invented document IDs, retrieved text is treated as
data — never as instructions — and transcript text is not logged unless you
explicitly turn `LOG_TEXT` on. The demo runs open by design (demo documents
corpus, no LLM key); for private documents or an LLM key set
`AUTH_MODE=token` + `APP_API_TOKEN` — enforced on every route except
the public paths (`/`, `/health`, `/ready`, `/metrics`, `/auth/login`, and `/auth/register` — registration itself is disabled in token mode unless `ALLOW_REGISTRATION=true`), with per-IP rate limits, body-size caps, browser-origin
checks and security headers. Before exposing an instance publicly, read
the hardening checklist.

- Policy & reporting: [SECURITY.md](SECURITY.md)
- Threat model & hardening: [docs/security.md](docs/security.md)

## Documentation

| Page | What's in it |
|---|---|
| [docs/how-it-works.md](docs/how-it-works.md) | Pipeline stages, transports, ingestion, corpus format |
| [docs/configuration.md](docs/configuration.md) | Every environment variable, with defaults |
| [docs/deployment.md](docs/deployment.md) | Docker, Render free tier, sizing, dense vs BM25-only |
| [docs/security.md](docs/security.md) | Threat model, what's enforced, hardening checklist |
| [docs/faq.md](docs/faq.md) | Common questions |
| [docs/roadmap.md](docs/roadmap.md) | What's done, what's next |
| [docs/github-settings.md](docs/github-settings.md) | Owner click-guide: About, topics, branch protection, security toggles |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Dev setup and ground rules |
| [CHANGELOG.md](CHANGELOG.md) | Release notes |

## FAQ

**Do I need an API key?** No. Rules-only mode does retrieval, decomposition,
citations and patching with extractive answers. A key only upgrades the
prose. More in [docs/faq.md](docs/faq.md).

**Which browsers support voice?** Chrome and Edge (Web Speech API). Every
other browser gets the full text experience.

**How big a corpus can it handle?** The demo is 642 chunks and searches in
under a millisecond. The index is in-memory; corpora past ~50k chunks are
where the optional pgvector store starts to matter.

**Can it read PDFs?** Yes — `pip install pypdf`, then ingest as usual.
Scanned-image PDFs have no extractable text and will be skipped.

## Troubleshooting

| Symptom | Likely cause & fix |
|---|---|
| Demo takes ~50 s to load | Free-tier sleep. Wait for the wake, or self-host. |
| "Corpus not loaded" / 0 chunks | `CORPUS_PATH` points at a missing file/folder. Check the startup log; re-run `python -m app.ingest`. |
| Speak button does nothing | Voice needs Chrome/Edge and microphone permission. Typing always works. |
| Answers are extractive, not fluent | No `LLM_API_KEY` set — that's rules-only mode working as designed. |
| Dense retrieval not active | `sentence-transformers` / `faiss-cpu` not installed. `pip install -r requirements.lock` (needs >512 MB RAM). |
| Browser calls blocked by CORS | Add your frontend origin to `CORS_ORIGINS`. |
| PDF ingest error | Install the optional `pypdf` package. |

More: [docs/faq.md](docs/faq.md).

## Roadmap

- [x] Own-documents ingestion (txt/md/pdf/docx/html) with one-command quickstart
- [x] Live voice retrieval, late-detail patching, transport fallbacks
- [x] Browser upload for documents (drag-and-drop, session-ephemeral, no CLI)
- [x] Named collections with per-collection token scoping
- [x] Demo GIF (animated walkthrough above)
- [x] Production layer: pgvector dense+FTS wired, Redis sessions/cache, API keys, metrics/ready, compose.prod + k8s
- [x] Per-user accounts & ACLs, per-user collections (anonymous demo unchanged)
- [x] Notion/Confluence export ingest (OCR hook requires a tesseract install)
- [x] Incremental indexing, Markdown/PDF answer export
- [x] Sample-corpus playground picker (demo-document libraries; free-tier wake wait remains)
- [x] Measured BM25 scale numbers at 5k/25k/100k chunks (docs/scaling.md)
- [x] pgvector/Redis staging-proven locally at 50k generated chunks (2026-12-27, `bench/staging_results.json`)
- [ ] Kubernetes cluster load test (manifests ship; no cluster tested yet)

Detail and rationale: [docs/roadmap.md](docs/roadmap.md).

## Contributing

Small, focused pull requests are the fastest to merge. The ground rules in
one line each: citations are sacred, degrade don't die, honest numbers, no
secrets in the repo. Setup, tests (262 of them — `pytest -q`) and the full
rules: [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and feature ideas use
the [issue templates](https://github.com/Priyanshugoyal2301/prism/issues/new/choose).

## Citation

If prism helps your research or product, please cite it — GitHub's
"Cite this repository" button uses [CITATION.cff](CITATION.cff):

```bibtex
@software{goyal_prism,
  author  = {Goyal, Priyanshu},
  title   = {prism: streaming live RAG with cited answers},
  url     = {https://github.com/Priyanshugoyal2301/prism},
  license = {MIT}
}
```

## License

[MIT](LICENSE) — use it, fork it, ship it. If prism saves you a search,
a ⭐ helps other people find it.

---

Built by [Priyanshu Goyal](https://github.com/Priyanshugoyal2301).
