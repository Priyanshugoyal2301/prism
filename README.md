# prism — Streaming Live RAG

**Retrieval that starts before you finish speaking.** prism streams transcript
chunks over WebSocket, decides *when* to retrieve, splits compound questions
into parallel sub-queries, and answers with verified citations — then patches
the answer in place when a late detail arrives, instead of restarting.

Built for Samsung PRISM GenAI Hackathon 3.0 · Theme 4. Runs fully offline in
rules-only mode (no LLM key); add a key for LLM synthesis.

> **Screenshot:** _placeholder — demo console capture to be added after deploy._
> Run it locally and open http://localhost:8000 to see the live console.

---

## Quick Start

```bash
git clone https://github.com/Priyanshugoyal2301/prism.git
cd prism
docker compose up --build
# Demo console:  http://localhost:8000
# API docs:      http://localhost:8000/api/docs
# Health:        http://localhost:8000/health
```

The demo corpus (`data/corpus/demo_corpus.json`, 18 synthetic policy
documents) is committed, so a fresh clone answers questions immediately.
No LLM key is required: without one the engine runs rules-only extractive
synthesis. To enable LLM synthesis, copy `.env.example` to `.env` and set
`LLM_API_KEY` (OpenAI-compatible or Gemini).

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
pip install fastapi "uvicorn[standard]" websockets pydantic \
  pydantic-settings rank-bm25 numpy httpx structlog
uvicorn app.main:app --port 8000
```

Dense retrieval (BGE-small + FAISS) activates automatically when
`sentence-transformers` and `faiss-cpu` are installed
(`pip install -r requirements.lock`); without them the engine degrades
gracefully to BM25-only and says so in the startup log.

**Try it:** open the console, pick the *workshop in Pune* scenario, and watch
the provisional answer, sub-queries, citation heat chips, and the v1 → v2
refinement patch stream in.

---

## How it works

```mermaid
flowchart TD
    A[Transcript chunks<br/>WebSocket / replay] --> B[Retrieval controller<br/>WAIT · NO_RETRIEVAL · RETRIEVE]
    B --> C[Multi-intent decomposer<br/>1..N orthogonal sub-queries]
    C --> D[Hybrid retrieval per sub-query<br/>BM25 + BGE-small + FAISS, RRF fusion]
    D --> E[Grounded synthesis<br/>claims with Doc_ID citations]
    E --> F[Citation verifier<br/>ID existence + support scoring]
    F --> G[Session claim graph<br/>versioned answers, delta patching]
    G --> H[JSONL telemetry<br/>every stage traced]
```

Key ideas: provisional retrieval fires on a stable partial utterance;
compound questions decompose into parallel sub-queries with an
orthogonality guard; a late constraint re-retrieves only the affected
sub-query and patches claims (delta, not restart); every citation is
checked against the retrieved pool, so hallucinated Doc IDs are rejected.

---
---

## Architecture at a Glance

```
Transcript chunks (WS / replay)
         │
         ▼
  Retrieval Controller          WAIT / NO_RETRIEVAL / RETRIEVE
  (rules-first, <5ms)           (entity+intent stability + drift signal)
         │ RETRIEVE
         ▼
  Multi-Intent Decomposer       1..N orthogonal sub-queries (LLM or rules)
         │
         ▼ (asyncio.gather — parallel)
  Hybrid Retrieval              BM25 + BGE-small-en-v1.5 + FAISS → RRF
         │
         ▼
  Grounded Synthesiser          Claims + [Doc_ID §Section] citations
  + Citation Verifier           ID existence + semantic support check
         │
         ▼
  Session / Claim Graph         Versioned answer, delta patching on refinement
         │
         ▼
  JSONL Telemetry               100% trace coverage (G6)
```

---

## Gates & Performance

| Gate | Target | Status |
|------|--------|--------|
| G1 Reproducibility | `docker compose up` works offline | ✅ |
| G2 Early retrieval | Retrieval starts before utterance end | 3/3 scenarios (offline replay) |
| G3 Multi-intent | Compound utterance → ≥2 sub-queries | 2/2 eligible scenarios |
| G4 Grounding | 0 hallucinated Doc IDs | 3/3 cited; verifier rejects unknown IDs |
| G5 Refinement | Delta-only update, no full restart | 2/2 eligible scenarios |
| G6 Telemetry | 100% trace coverage | 3/3 scenarios |

**Latency, honestly:** ~160 ms end-to-end was measured in offline replay
(n=3 scripted scenarios, rules-only mode, dense retrieval on). It is not a
live-traffic number. Reproduce with `python bench/replay.py --all`.

---

## Running the Benchmark

```bash
# Run all bundled scenarios
python bench/replay.py --all

# Run a specific scenario
python bench/replay.py --scenario scenario_01_workshop_pune

# Run with verbose telemetry output
python bench/replay.py --scenario scenario_02_late_detail_trip --verbose
```

---

## Running Tests

```bash
pytest tests/ -v   # 46 tests, incl. failure-path hardening
```

---

## Configuration

All settings are in `.env`. Key options:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_API_KEY` | *(empty)* | Leave blank for rules-only mode (G1) |
| `LLM_BASE_URL` | OpenAI | Any OpenAI-compatible endpoint (Gemini, Mistral, Ollama) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense retrieval model |
| `RERANK_ENABLED` | `false` | Enable cross-encoder rerank (P1 ablation) |
| `CONTROLLER_DEBOUNCE_S` | `0.4` | Minimum seconds between retrievals |
| `CORPUS_PATH` | `data/corpus` | Path to corpus directory |
| `DEBUG_ADMIN` | `false` | Enable `/session/{id}/state` debug endpoint |

---

## Corpus Format

The loader accepts files in `data/corpus/`. Supported formats:

**JSONL / JSON** (recommended):
```json
{
  "doc_id": "Doc_01",
  "title": "Corporate Event Venue Guide",
  "sections": [
    {"id": "§1", "heading": "Overview", "body": "..."},
    {"id": "§2", "heading": "Capacity", "body": "..."}
  ]
}
```

**Markdown** (.md): `##` headings become section boundaries.
**TXT**: Treated as a single-section document.

Corrupt entries are skipped with a warning; an empty or missing corpus
boots the server with retrieval disabled rather than crashing.

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check + index status |
| `/ws/stream/{session_id}` | WS | Live chunk streaming |
| `/replay` | POST | Run a scripted scenario |
| `/session/{id}/reset` | POST | Clear session state |
| `/session/{id}/state` | GET | Debug: session state (requires `DEBUG_ADMIN=true`) |
| `/metrics` | GET | Aggregate telemetry |
| `/scenarios` | GET | List bundled scenarios |
| `/` | GET | Demo console |
| `/api/docs` | GET | OpenAPI documentation |

---

## WebSocket Protocol

**Client → Server:**
```json
{"type": "chunk", "chunk_id": "c3", "text": "...", "t_start_s": 1.6}
{"type": "utterance_end"}
{"type": "reset"}
```

**Server → Client:**
```json
{"type": "controller_decision", "payload": {"decision": "RETRIEVE", "trigger": "provisional", "reason": "provisional_stable"}}
{"type": "decomposition", "payload": {"sub_queries": [...]}}
{"type": "retrieval_started", "payload": {"sub_query_id": "sq1", "query": "..."}}
{"type": "answer_complete", "payload": {"version": 1, "answer": "...", "citations": ["Doc_01 §2"]}}
{"type": "answer_diff", "payload": {"version_from": 1, "version_to": 2, "ops": [...]}}
```

---

## Repository Layout

```
app/
  main.py              FastAPI app wiring + startup
  gateway.py           Pipeline orchestrator + WS/replay
  controller.py        Retrieval controller (rules + drift signal)
  decomposer.py        Multi-intent decomposer
  llm.py               Provider-agnostic LLM client
  telemetry.py         JSONL telemetry writer
  config.py            Settings from environment
  schemas.py           All Pydantic v2 models
  retrieval/
    index.py           Corpus loader + chunker + IndexManager
    bm25.py            BM25 sparse retrieval
    dense.py           Dense (BGE-small) + FAISS
    fusion.py          RRF + speculative cache
    rerank.py          Cross-encoder rerank (P1, behind flag)
  synthesis/
    session.py         Session state + claim graph + delta patching
    synth.py           Grounded synthesiser + reformat
    verifier.py        Citation verifier (ID + semantic support)
bench/
  replay.py            CLI replay + G2-G6 metrics
  generate_streams.py  Synthetic stream generator (dev/eval set)
  scenarios/           Bundled JSONL scenario files
data/corpus/           Demo corpus (committed); swap in your own
docs/                  Architecture brief, benchmark report, telemetry schema
frontend/              Demo console (static HTML/JS, GitHub Pages)
render.yaml            Render Blueprint (free backend service)
requirements-deploy.txt  Slim BM25-only deps for free-tier hosting
tests/                 Unit tests
```

---

## Deploy (free tier, split hosting)

The demo is split in two, both on free plans:

| Piece | Host | Config |
|-------|------|--------|
| Static frontend (`frontend/`) | GitHub Pages | `.github/workflows/pages.yml` |
| FastAPI backend | Render free web service | `render.yaml` + `Dockerfile` |

**Backend (Render):** dashboard → New → Blueprint → pick this repo.
`render.yaml` creates a free Docker service with `/health` as the health
check, `AUTH_MODE=open`, and `CORS_ORIGINS` already allowing the Pages
origin. The container binds `$PORT` (Render injects it; 8000 locally).
Optionally set `LLM_API_KEY` in the dashboard for LLM synthesis —
blank is fine, rules-only mode is fully functional.

**Frontend (GitHub Pages):** one-time: repo Settings → Pages →
Source: **GitHub Actions**. Then set `API_BASE` at the top of the
script in `frontend/index.html` to the Render service URL
(e.g. `https://prism-rag.onrender.com`) and push — the workflow
publishes `frontend/` to `https://priyanshugoyal2301.github.io/prism/`.
Until `API_BASE` is set, the page honestly shows "backend not
configured" instead of pretending to connect. (Cloudflare Pages works
as an alternative static host; add its origin to `CORS_ORIGINS`.)

**Free-tier reality, stated plainly:**

- Render free = 512 MB RAM. Dense retrieval (BGE-small + FAISS + torch)
  does not fit, so the deploy image installs `requirements-deploy.txt`
  (BM25-only) and the engine runs BM25 retrieval with the same
  controller, decomposer, citation verifier and patching. Dense needs
  a host with >512 MB: install `requirements.lock` there and it
  activates automatically.
- The backend sleeps after ~15 min idle; the first request can take
  ~50 s to wake. The console shows a "backend waking" state and
  retries on its own. Free instance hours are shared across the
  Render account, so keep-alive pinging is only worth it during
  review/demo hours, not 24×7.

---

## Submission

Tag: `PRISM_GENAI_HACKATHON_Y2026`

```bash
git tag -a PRISM_GENAI_HACKATHON_Y2026 -m "PRISM Gen AI Hackathon Y2026 Final Submission"
git push origin PRISM_GENAI_HACKATHON_Y2026
```

Deadline: **25 Sep 2026, 11:59 PM IST**
