<p align="center"><img src="docs/assets/hero.svg" alt="prism — speak, the beam splits to your documents, a cited answer comes back" width="960"></p>

<p align="center">
  <a href="https://github.com/Priyanshugoyal2301/prism/actions/workflows/ci.yml"><img alt="tests" src="https://github.com/Priyanshugoyal2301/prism/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-MIT-green"></a>
  <img alt="no API key needed" src="https://img.shields.io/badge/API%20key-not%20required-orange">
</p>

# prism — talk to your documents, get cited answers

**What:** point prism at a folder of your own documents (`.txt`, `.md`, `.pdf`),
then ask by voice or text. Retrieval starts *while you are still speaking*,
compound questions split into parallel searches, and every claim in the answer
carries a citation you can check — `Your doc · Section 2`, not a made-up source.

**Why:** normal RAG waits for you to finish, searches once, and asks you to
trust the paragraph. prism searches early, searches in parallel, verifies each
claim against its source chunk, and when you add a late detail ("actually,
45 people, vegetarian only") it patches only the affected claim and shows the
v1 → v2 diff instead of restarting.

**Live demo:** https://prism-rag.onrender.com (free tier — first load may take
~50 s to wake; a 216-document demo knowledge base is loaded).

---

## Quickstart

### Option A — Docker (one command)

```bash
git clone https://github.com/Priyanshugoyal2301/prism.git
cd prism
docker compose up --build
# open http://localhost:8000
```

### Option B — your own documents in 3 steps

```bash
pip install fastapi "uvicorn[standard]" websockets pydantic pydantic-settings \
            rank-bm25 numpy httpx structlog        # add pypdf for PDF files

python -m app.ingest sample_docs/                  # 1. ingest (try the samples)
#    -> writes data/corpus/custom_corpus.json
CORPUS_PATH=data/corpus/custom_corpus.json \
  uvicorn app.main:app --port 8000                 # 2. serve your corpus
# 3. open http://localhost:8000, tap Speak (Chrome/Edge) or type, and ask:
#    "What is the late fee at the library and when does the bakery open?"
```

Swap `sample_docs/` for your own folder — handbooks, policy PDFs, course
notes, a wiki export. Ingestion chunks with overlap (300 words / 40 overlap by
default; `--chunk-words` / `--overlap-words` to tune) and keeps headings as
citable sections. `CORPUS_PATH` accepts a corpus file *or* a folder. No LLM
key is required: without one, answers are extractive and rules-only; set
`LLM_API_KEY` in `.env` (see `.env.example`) for LLM synthesis.

---

## How it feels

- **Voice, live.** Tap **Speak** once and keep talking. As words settle,
  document cards and citations appear mid-sentence — there is no send step.
  Pause, and the final cited answer lands (read aloud if you enable it).
- **Text, streamed.** Type a compound question and watch it decompose into
  parallel sub-queries, each retrieving separately.
- **Late details patch, not restart.** Add a correction after the answer and
  only the affected claim changes, with a visible diff.
- **Citations you can audit.** Every claim is checked against its source
  chunk; unsupported claims and invented document IDs are rejected.

<p align="center"><img src="docs/assets/architecture.svg" alt="prism architecture" width="960"></p>

### Transport layers (why the demo never dies)

Live streaming tries **WebSocket** first, falls back to **SSE** (plain HTTP,
survives proxies that block socket upgrades), then to a plain **HTTP**
request/response. A diagnostics line in the console shows which transport
carried your answer.

### Honest numbers

Measured on the bundled corpus (216 documents / 642 chunks, BM25-only as
deployed on the free tier, cache-cold, 12 queries × 50 rounds,
`bench/latency.py`): **BM25 p50 0.68 ms / p95 0.98 ms**, hybrid p50 0.81 ms.
Retrieval is not the bottleneck — network and cold-start wake are. Dense
retrieval (BGE-small + FAISS, RRF-fused with BM25) activates automatically
when `sentence-transformers` and `faiss-cpu` are installed
(`pip install -r requirements.lock`); otherwise prism degrades to BM25-only
and says so at startup. Offline replay of the bundled scenarios completes in
~160 ms end-to-end (rules-only).

---

## Configuration

Copy `.env.example` to `.env`. The ones you will actually touch:

| Variable | Default | What it does |
|---|---|---|
| `CORPUS_PATH` | `data/corpus` | Corpus file or folder to serve |
| `LLM_API_KEY` | _(blank)_ | Blank = rules-only extractive answers |
| `LLM_PROVIDER` | `openai` | `openai` or `gemini` (OpenAI-compatible base URL) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense retrieval model |
| `TOP_K_RETRIEVAL` / `TOP_K_RERANK` | `20` / `4` | Candidates fetched / kept |
| `AUTH_MODE` | `open` | `token` requires `APP_API_TOKEN` |
| `CORS_ORIGINS` | demo + localhost | Comma-separated allowed origins |
| `LOG_TEXT` | `false` | Log transcript text (local debug only) |

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Corpus size, transport and index status |
| `POST /ask` | One question → cited answer (JSON) |
| `GET /ask/stream?question=…` | Same, streamed as SSE events |
| `POST /ask/late` | Late detail → patched answer + diff |
| `WS /ws` | Streaming transcript chunks in, events out |
| `GET /api/docs` | Interactive OpenAPI docs |

## Repository layout

```
app/            FastAPI server: controller, decomposer, retrieval, synthesis
  ingest.py     your documents -> corpus JSON  (python -m app.ingest)
frontend/       single-file live console (voice, beam, cards, diff)
sample_docs/    4 example documents to ingest and ask about
data/corpus/    bundled 216-document demo knowledge base
bench/          latency bench + replayable scenarios
tests/          pytest suite (ingest, transports, voice, verifier, …)
docs/           architecture notes, decisions, benchmark report
```

## Roadmap

- [x] Own-documents ingestion (txt/md/pdf) with one-command quickstart
- [x] Live voice retrieval, late-detail patching, transport fallbacks
- [ ] Browser upload for documents (drag-and-drop, no CLI)
- [ ] Persistent vector store option (pgvector) for corpora past ~50k chunks
- [ ] More ingest formats (docx, html, Notion/Confluence export)
- [ ] Multi-corpus / per-user collections with access control
- [ ] Demo GIF + hosted playground with sample corpora

Ideas and pull requests welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Tests

```bash
pip install pytest httpx
pytest -q
```

## License

[MIT](LICENSE) — use it, fork it, ship it. If prism saves you a search,
a ⭐ helps other people find it.
