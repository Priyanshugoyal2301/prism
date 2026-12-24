# prism — Streaming Live RAG

**Retrieval that starts before you finish speaking.** prism streams transcript
chunks over WebSocket, decides *when* to retrieve, splits compound questions
into parallel sub-queries, and answers with verified citations — then patches
the answer in place when a late detail arrives, instead of restarting.

A streaming-RAG prototype built for pitch and interview demos. Runs fully
offline in rules-only mode (no LLM key); add a key for LLM synthesis.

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

The corpus is committed, so a fresh clone answers questions immediately:
216 documents / 642 chunks in total — 18 hand-written demo policy documents
(`data/corpus/demo_corpus.json`, 36 sections) plus a 198-document synthetic
company knowledge base (`data/corpus/knowledge_base.json`, 606 sections,
~475 KB) spanning HR, IT, finance, travel services, product support,
facilities, security, engineering, and sales/customer success. The
knowledge base is generated deterministically (seeded, stdlib-only, no
network) by `scripts/generate_corpus.py`; re-running it reproduces the
file byte-for-byte.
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

An optional `metadata` object (`domain`, `owner`, `updated`, `title`) is
carried through to chunks; the generated knowledge base uses it, with
doc IDs like `KB_HR_001`, `KB_IT_001`, `KB_SUP_001`. Regenerate it with:

```bash
python scripts/generate_corpus.py   # deterministic; same seed, same file
```

Corrupt entries are skipped with a warning; an empty or missing corpus
boots the server with retrieval disabled rather than crashing.

---

## Scaling the corpus: in-backend vs Supabase pgvector

**Today the corpus lives in the backend, on purpose.** 642 chunks is
~475 KB of JSON. At this size the in-process index is effectively free:
measured locally, the BM25 index builds in ~40 ms at startup and a query
scores in ~0.6 ms, with no network hop, no extra account or API key, and
nothing to wake up before a demo. It fits comfortably in a 512 MB
free-tier instance alongside FastAPI, it is versioned in git next to the
code that reads it, and a fresh clone works offline. Moving 642 chunks
into a hosted database would add a signup, a connection string to manage,
and a network round trip to every provisional retrieval — the exact
latency this prototype exists to avoid — in exchange for capacity we do
not yet need.

**What Supabase would give us.** Supabase is hosted Postgres with the
`pgvector` extension available, so dense vectors can live next to the
document rows and be searched with an ANN index instead of FAISS in
process memory. Its free tier has historically included roughly 500 MB
of database storage, which is far more than this corpus needs, but free
projects have also historically paused after a period of inactivity
(around a week) and needed a manual resume — check the current terms
before relying on either figure, as free-tier limits change. A paused
database in front of a live demo is a worse failure mode than a 475 KB
file in the repo. Note also that pgvector stores and searches vectors;
it does not compute embeddings. Query embedding still needs the
BGE-small model somewhere (a bigger instance, or a hosted embedding
API), so pgvector alone does not make dense retrieval fit a 512 MB box.

**Latency as the corpus grows.** The current BM25 path
(`rank_bm25`'s `get_scores`) scores *every* chunk on each query, so cost
grows roughly linearly: ~0.6 ms at 642 chunks implies on the order of
tens of milliseconds at ~50k chunks and several hundred milliseconds at
~500k — too slow for retrieval that is supposed to start mid-utterance,
before counting startup parse time and the RAM held by the token lists.
A pgvector HNSW index is approximate-nearest-neighbour, so its search
cost grows sub-linearly; the trade is a network hop (single-digit to
tens of milliseconds depending on region) on every query, which only
pays off once the in-process scan is the bigger number.

**When to switch.** Move to Supabase/pgvector when one of these becomes
true, not before:

- the corpus passes roughly **50k chunks** (JSON in the tens of MB,
  startup and per-query scan costs stop being negligible);
- **more than one backend instance** serves traffic, so each replica
  duplicating the index — and disagreeing about updates — becomes real;
- documents need **live updates without a redeploy** (an admin edits a
  policy and the next query must see it);
- **dense retrieval is required but the host cannot hold** the embedding
  model + FAISS index in RAM, and query embedding is solved separately;
- per-tenant or per-user **access control** over documents is needed
  (Postgres row-level security beats filtering in application code).

**Migration sketch.** The loader's `Document`/`Section` shape maps
directly onto two tables; `vector(384)` matches BGE-small-en-v1.5's
output dimension. HNSW is the safer default index at small-to-medium
scale (IVFFlat needs enough rows to train its lists and a tuned
`lists`/`probes` pair); the `tsvector` column keeps a lexical path for
hybrid fusion alongside the dense one.

```sql
create extension if not exists vector;

create table documents (
    doc_id   text primary key,          -- 'Doc_01', 'KB_HR_001', ...
    title    text not null,
    domain   text,
    owner    text,
    updated  date,
    metadata jsonb not null default '{}'
);

create table chunks (
    id          bigint generated always as identity primary key,
    doc_id      text not null references documents (doc_id) on delete cascade,
    section_id  text not null,          -- '§1', '§2', ...
    heading     text,
    body        text not null,
    token_count int,
    embedding   vector(384),            -- BGE-small-en-v1.5
    fts         tsvector generated always as
                (to_tsvector('english', coalesce(heading, '') || ' ' || body)) stored,
    unique (doc_id, section_id)
);

create index chunks_embedding_hnsw on chunks
    using hnsw (embedding vector_cosine_ops) with (m = 16, ef_construction = 64);
create index chunks_fts_gin on chunks using gin (fts);

-- Dense top-k, callable from the backend via PostgREST RPC or psycopg.
create or replace function match_chunks(
    query_embedding vector(384),
    match_count int default 20,
    filter_domain text default null
) returns table (
    chunk_id text, doc_id text, section_id text,
    heading text, body text, similarity float
) language sql stable as $$
    select c.doc_id || ' ' || c.section_id, c.doc_id, c.section_id,
           c.heading, c.body,
           1 - (c.embedding <=> query_embedding)
    from chunks c
    join documents d on d.doc_id = c.doc_id
    where filter_domain is null or d.domain = filter_domain
    order by c.embedding <=> query_embedding
    limit match_count;
$$;
```

Ingestion would reuse the existing loader and chunker, embed each chunk
once, and upsert on `(doc_id, section_id)` so re-runs are idempotent;
the retriever would call `match_chunks` for the dense leg and keep RRF
fusion unchanged. Until the triggers above fire, that is documented
headroom, not work in progress.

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
data/corpus/           Corpus (committed): 18 demo docs + 198-doc generated KB
scripts/
  generate_corpus.py   Deterministic knowledge-base corpus generator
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

