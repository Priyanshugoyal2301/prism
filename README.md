<p align="center"><img src="docs/assets/hero.svg" alt="prism — speak, the beam splits to your documents, a cited answer comes back" width="960"></p>

<p align="center">
  <a href="https://github.com/Priyanshugoyal2301/prism/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Priyanshugoyal2301/prism/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-green"></a>
  <img alt="93 tests" src="https://img.shields.io/badge/tests-93%20passing-brightgreen">
  <img alt="No API key required" src="https://img.shields.io/badge/API%20key-not%20required-orange">
  <a href="https://prism-rag.onrender.com"><img alt="Live demo" src="https://img.shields.io/badge/demo-live-blueviolet"></a>
  <a href="CONTRIBUTING.md"><img alt="PRs welcome" src="https://img.shields.io/badge/PRs-welcome-ff69b4"></a>
</p>

# prism — talk to your documents, get cited answers

**prism is a streaming live RAG engine.** Point it at a folder of your own
documents (`.txt`, `.md`, `.pdf`), then ask by voice or text. Retrieval starts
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
| Citations | Sometimes, often unverified | The result list itself | **Every claim cited and checked** against its source chunk; invented document IDs are rejected |
| You add a late detail | Restart the whole turn | Re-type the search | **Only the affected claim is patched**, with a visible v1 → v2 diff |
| Needs an LLM API key | Usually | No | **No** — rules-only mode is fully functional |
| If WebSocket is blocked | Chat breaks | n/a | **Falls back WebSocket → SSE → HTTP** automatically |
| Your documents | Uploaded to a vendor | Indexed by a vendor | **Local folder → local corpus file**, self-hosted |

## Features

| Feature | What it means for you |
|---|---|
| 🎙️ **Live voice retrieval** | Tap **Speak** once and keep talking. Document cards and citations appear mid-sentence — there is no send step. Pause, and the final cited answer lands. |
| 🔀 **Parallel decomposition** | "What is the late fee *and* when does the bakery open?" becomes two searches run at the same time, not one muddled query. |
| 📌 **Verified citations** | Each claim is checked against the chunk it cites. Unsupported claims are dropped or flagged uncertain; a citation to a document that does not exist can never pass. |
| ✏️ **Late-detail patching** | "Actually, 45 people, vegetarian only" patches only the affected claim and shows the diff — no full restart. |
| 🔍 **Hybrid retrieval** | BM25 keyword search always on; dense search (BGE-small embeddings + FAISS) joins automatically when installed, fused with Reciprocal Rank Fusion. |
| 📂 **Bring your own documents** | `python -m app.ingest my_docs/` turns `.txt` / `.md` / `.pdf` files into a corpus, headings kept as citable sections. |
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
   browser's built-in speech recognition; no audio is uploaded to prism).
2. Keep talking. As words settle, prism decides the question is
   retrievable and document cards with citations appear **mid-sentence**.
3. Pause. The final answer lands with citations, read aloud if you enable
   voice output.
4. Add a correction out loud or in the late-detail box — only the affected
   claim changes, with a v1 → v2 diff.

No microphone or an unsupported browser? Typing works identically; the same
pipeline streams over the same transports.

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
5. **Citation verifier** checks every claim against its cited chunk before
   you see it. Claims that fail are removed or flagged uncertain.
6. **Late details** re-run only the affected sub-query and patch the answer,
   showing exactly what changed.

Deep dive: [docs/how-it-works.md](docs/how-it-works.md).

### Honest numbers

Measured on the bundled demo corpus (216 documents / 642 chunks, BM25-only
as deployed on the free tier, cache-cold, 12 queries × 50 rounds,
`bench/latency.py`): **BM25 p50 0.68 ms / p95 0.98 ms** at 642 chunks;
hybrid p50 0.81 ms. Offline replay of the bundled scenarios completes in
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
proxy: no secrets in the repo (keys live in a git-ignored `.env`), citation
verification rejects invented document IDs, retrieved text is treated as
data — never as instructions — and transcript text is not logged unless you
explicitly turn `LOG_TEXT` on. The demo runs open by design (synthetic
corpus, no LLM key); for private documents or an LLM key set
`AUTH_MODE=token` + `APP_API_TOKEN` — enforced on every route except `/`
and `/health`, with per-IP rate limits, body-size caps, browser-origin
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
where a persistent vector store (roadmap) starts to matter.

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

- [x] Own-documents ingestion (txt/md/pdf) with one-command quickstart
- [x] Live voice retrieval, late-detail patching, transport fallbacks
- [ ] Browser upload for documents (drag-and-drop, no CLI)
- [ ] Persistent vector store option (pgvector) for corpora past ~50k chunks
- [ ] More ingest formats (docx, html, Notion/Confluence export)
- [ ] Multi-corpus / per-user collections with access control
- [ ] Demo GIF + hosted playground with sample corpora

Detail and rationale: [docs/roadmap.md](docs/roadmap.md).

## Contributing

Small, focused pull requests are the fastest to merge. The ground rules in
one line each: citations are sacred, degrade don't die, honest numbers, no
secrets in the repo. Setup, tests (83 of them — `pytest -q`) and the full
rules: [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and feature ideas use
the [issue templates](https://github.com/Priyanshugoyal2301/prism/issues/new/choose).

## Citation

If prism helps your research or product, please cite it — GitHub's
"Cite this repository" button uses [CITATION.cff](CITATION.cff):

```bibtex
@software{goyal_prism,
  author  = {Goyal, Priyanshu},
  title   = {prism: streaming live RAG with verified citations},
  url     = {https://github.com/Priyanshugoyal2301/prism},
  license = {MIT}
}
```

## License

[MIT](LICENSE) — use it, fork it, ship it. If prism saves you a search,
a ⭐ helps other people find it.

---

Built by [Priyanshu Goyal](https://github.com/Priyanshugoyal2301).
