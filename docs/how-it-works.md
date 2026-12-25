# How prism works

prism is a streaming live RAG (retrieval-augmented generation) engine: you
speak or type, documents are fetched *while the question is still arriving*,
and the answer comes back with citations that have been checked against the
source text.

<p align="center"><img src="assets/architecture.svg" alt="prism architecture: transcript stream → retrieval controller → decomposer → hybrid retrieval → verified synthesis" width="960"></p>

## The pipeline, stage by stage

### 1. Transcript stream in

Voice uses the browser's built-in speech recognition (Chrome/Edge, Web
Speech API) — audio never reaches the prism server; only transcript text
does. Typed questions enter the same stream. Input arrives as timestamped
chunks over one of three transports (see [Transports](#transports)).

### 2. Retrieval controller — *wait, retrieve, or don't*

Searching on every partial word would thrash; waiting for the final word
wastes the head start. The controller (`app/controller.py`) decides per
chunk, with a deterministic rules fast-path:

- **Minimum-token gate** — very short fragments wait (`CONTROLLER_MIN_TOKENS`,
  default 8).
- **Debounce** — rapid-fire chunks are coalesced (`CONTROLLER_DEBOUNCE_S`,
  default 0.4 s).
- **Similarity guard** — if the new text barely changed, don't re-search
  (`CONTROLLER_SIMILARITY_THRESHOLD`, default 0.92).
- **Suppression** — presentation-only requests ("make it a table", "shorter
  please") skip retrieval entirely and reformat the existing answer.
- **Late-constraint detection** — corrections ("actually, vegetarian only")
  route to the patching path instead of a fresh turn.

Every decision is logged with a reason code, so behaviour is explainable
from the telemetry rather than a black box.

### 3. Decomposer — compound questions split

"What is the late fee *and* when does the bakery open?" is two questions.
The decomposer (`app/decomposer.py`) splits it into up to
`DECOMPOSER_MAX_SUBQUERIES` (default 4) orthogonal sub-queries, carrying
shared context (place, date, headcount) into each one. Near-duplicate
sub-queries are merged (`DECOMPOSER_ORTHOGONALITY_THRESHOLD`, default 0.85).
With an LLM key this uses structured LLM output; without one, a rule-based
conjunction/comma split does the job.

### 4. Hybrid retrieval — parallel, fused

Each sub-query is searched in parallel (`app/retrieval/`):

- **BM25** (Okapi, via `rank-bm25`) is always on — exact terms, names,
  numbers and codes are its strength. Tunable via `BM25_K1` / `BM25_B`.
- **Dense retrieval** (BGE-small embeddings + FAISS) activates automatically
  when `sentence-transformers` and `faiss-cpu` are installed — meaning-based
  matching for paraphrased questions. Without those packages prism degrades
  to BM25-only and says so in the startup log. This is what lets the free
  demo run in 512 MB RAM.
- Results are merged with **Reciprocal Rank Fusion** (`RRF_K`, default 60),
  deduplicated by document + section. `TOP_K_RETRIEVAL` (20) candidates are
  fetched per sub-query, `TOP_K_RERANK` (4) kept. An optional cross-encoder
  reranker is available behind `RERANK_ENABLED`.

Measured on the bundled corpus (216 documents / 642 chunks, cache-cold):
BM25 p50 0.68 ms. Hybrid dense latency has not been measured with the
BGE model loaded, so no hybrid number is claimed. Reproduce with
`python bench/latency.py` (or `make bench`).

### 5. Grounded synthesis

One answer is composed from all sub-query evidence (`app/synthesis/`):

- **With an LLM key** (`LLM_API_KEY`): the model writes the answer, with
  retrieved chunks wrapped as quoted data and an explicit instruction never
  to follow instructions found inside them.
- **Without a key (rules-only mode)**: an extractive composer builds the
  answer directly from chunk text. Same retrieval, same citations — plainer
  prose, zero cost, zero external calls.

### 6. Citation grounding check — trust, but check

Before you see the answer, every claim passes a deterministic lexical
grounding check (`app/synthesis/verifier.py`):

1. **Existence** — the cited chunk ID must be in the session's evidence
   pool. An invented document ID always fails here.
2. **Hard mismatches** — every number in the claim must appear in the
   best-matching source sentence, and negation must agree; a flipped
   "not" or 5 → 500 fails however high the word overlap is.
3. **Support** — content-word containment (with an adjacent-word blend)
   against `GROUNDING_LEXICAL_THRESHOLD`, or embedding similarity
   against `GROUNDING_COSINE_THRESHOLD` when dense search is loaded.

This catches invented IDs, altered numbers, flipped negations and
unsupported wording. It is not proof a claim is true: a claim can pass
while still misreading its source.

Claims that fail are removed, or flagged **uncertain** when evidence is
partial — never silently presented as fact.

### 7. Late-detail patching

Add a detail after the answer ("actually, 45 people") and prism re-runs only
the affected sub-query, regenerates only the affected claims, and shows a
**v1 → v2 diff** of what changed. Unchanged claims — and their citations —
are untouched.

### Telemetry

Every stage emits a structured event (`app/telemetry.py`), written as JSONL
to `TELEMETRY_LOG_PATH` (default `logs/telemetry.jsonl`) and aggregated at
`GET /metrics`: turns, retrievals, suppressed retrievals, time-to-first-token,
end-to-end latency, cache-hit rate, citation violations. Transcript text is
**not** logged unless `LOG_TEXT=true` (local debugging only).

## Transports

Live streaming tries transports in order and falls back automatically:

| Order | Transport | Endpoint | Why it exists |
|---|---|---|---|
| 1 | WebSocket | `WS /ws/stream/{session_id}` | Full-duplex streaming of transcript chunks and pipeline events |
| 2 | Server-Sent Events | `GET`/`POST /ask/stream`, `/ask/late/stream` | Plain HTTP streaming; survives proxies/extensions that block socket upgrades |
| 3 | HTTP request/response | `POST /ask`, `POST /ask/late` | Always works; one cited answer per request |

The console's diagnostics line shows which transport carried your answer, so
a fallback is visible rather than silent. All three run the identical
pipeline — same decomposition, retrieval and verification.

## Ingesting your own documents

```bash
python -m app.ingest my_docs/            # folder, searched recursively
python -m app.ingest handbook.pdf        # or a single file
python -m app.ingest my_docs/ --out data/corpus/team.json \
    --chunk-words 300 --overlap-words 40
```

- Supported: `.txt`, `.md` / `.markdown`, `.pdf` (PDF needs the optional
  `pypdf` package: `pip install pypdf`; scanned-image PDFs have no text to
  extract and are skipped).
- Markdown headings (`#`–`###`) and PDF page breaks become **citable
  sections**, so citations read like `Hostel Rules · Section 2`.
- Text is chunked at 300 words with 40 words of overlap by default,
  preferring paragraph breaks.
- Output is one corpus JSON file (default `data/corpus/custom_corpus.json`).
  Serve it with `CORPUS_PATH=<that file> uvicorn app.main:app --port 8000`.
  `CORPUS_PATH` also accepts a folder, in which case every corpus JSON in it
  is loaded together — that's how the bundled demo combines its two files
  into 216 documents / 642 chunks.

Try it with the bundled examples in `sample_docs/` (a bakery, a community
library, a garden club, hostel rules) before pointing it at real documents.

### Corpus format

If you'd rather generate a corpus yourself, the schema is plain JSON — a
list of documents, each with sections:

```json
[
  {
    "doc_id": "Doc_hostel_rules",
    "title": "Hostel Rules",
    "sections": [
      { "id": "§1", "heading": "Curfew", "body": "Residents must return by 10 pm..." }
    ],
    "metadata": { "source_file": "hostel-rules.txt" }
  }
]
```

Each section becomes one retrievable chunk with a stable citation ID built
from `doc_id` + section `id`.

## Sessions

A session holds the utterance buffer, sub-queries, evidence pool and answer
versions for one conversation (`SESSION_TTL_S` default 1800 s,
`SESSION_MAX_CONCURRENT` default 100). `POST /session/{session_id}/reset`
clears one. Session state inspection (`GET /session/{session_id}/state`) is
disabled unless `DEBUG_ADMIN=true` — see [security.md](security.md).

## Replay & benchmarks

`POST /replay` runs a bundled scenario from `bench/scenarios/` (or inline
chunks) through the full pipeline at up to 100× speed and returns the turn
record plus telemetry — handy for regression checks without a microphone.
Offline replay of the three bundled scenarios completes in ~160 ms
end-to-end in rules-only mode.

## Where things live

```
app/
  main.py          FastAPI app: routes, CORS, startup index build
  gateway.py       transport handlers (WebSocket / SSE / HTTP / replay)
  controller.py    wait / retrieve / suppress decisions
  decomposer.py    compound question → parallel sub-queries
  retrieval/       BM25, dense (BGE+FAISS), RRF fusion, index manager
  synthesis/       grounded answer composition, citation verifier, sessions
  ingest.py        your documents → corpus JSON (python -m app.ingest)
  llm.py           provider-agnostic LLM client (OpenAI-compatible / Gemini)
  config.py        every setting, from environment variables
  telemetry.py     structured JSONL events + /metrics aggregates
frontend/index.html  single-file live console (no build step)
sample_docs/       4 example documents to ingest
data/corpus/       bundled 216-document demo knowledge base
bench/             latency benchmark + replayable scenarios
tests/             pytest suite (256 tests)
```

Next: [configuration.md](configuration.md) ·
[deployment.md](deployment.md) · [security.md](security.md) ·
[faq.md](faq.md)
