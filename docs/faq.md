# Frequently asked questions

## Getting started

**Do I need an API key?**
No. Without `LLM_API_KEY`, prism runs in rules-only mode: retrieval,
decomposition, citation verification and late-detail patching all work, and
answers are composed extractively from your documents. Adding a key
(OpenAI-compatible or Gemini) upgrades answer prose to LLM-written text.
Nothing else changes.

**How do I use my own documents?**
Three steps: `python -m app.ingest my_docs/`, then serve with
`CORPUS_PATH=data/corpus/custom_corpus.json`, then open the console.
Supported formats are `.txt`, `.md`/`.markdown` and `.pdf` (PDF needs
`pip install pypdf`). Details in [how-it-works.md](how-it-works.md#ingesting-your-own-documents).

**Why does the live demo take ~50 seconds to load?**
The demo runs on a free hosting tier that sleeps after ~15 minutes idle;
the first request wakes it. That's hosting, not prism — retrieval at demo
corpus size is sub-millisecond. Self-hosting removes the wake-up entirely.

**Which browsers support voice?**
Chrome and Edge, via the Web Speech API. Speech recognition runs in the
browser, so audio never reaches the prism server. Other browsers get the
full text experience over the same pipeline.

## Answers & citations

**Can prism make up a citation?**
A citation to a document that doesn't exist cannot pass verification: the
verifier checks every cited chunk ID against the session's evidence pool,
then checks that the claim is actually supported by the cited chunk.
Unsupported claims are removed or flagged uncertain. That doesn't make
answers infallible — a claim can be supported by a chunk that is itself
outdated — but every claim is traceable to a source you can open.

**What does "uncertain" on a claim mean?**
The evidence for that claim was partial: something relevant was retrieved,
but support fell below the grounding thresholds. prism shows the claim with
the flag rather than hiding it or presenting it as fact.

**What if my documents don't contain the answer?**
Retrieval returns weak or no evidence, and the answer says so (claims are
dropped or flagged) instead of filling the gap from model memory. In
rules-only mode there is no model memory to fill from at all.

**What is a "late detail"?**
A correction or addition after the answer — "actually, 45 people,
vegetarian only". prism re-runs only the affected sub-query, patches only
the affected claims, and shows a v1 → v2 diff.

## Scale & performance

**How big a corpus can it handle?**
The bundled demo is 216 documents / 642 chunks, searched at BM25 p50
0.68 ms. The index is in memory, which comfortably covers team-scale
document sets (thousands of chunks). Past roughly 50k chunks you'll want
the persistent vector store option on the [roadmap](roadmap.md). We publish
measured numbers at stated corpus sizes rather than extrapolating — run
`python bench/latency.py` against your own corpus for your number.

**BM25-only or hybrid — which am I running?**
Check the startup log: it states whether dense retrieval (BGE-small +
FAISS) is active. The Docker/free-tier image is BM25-only by design (512 MB
RAM); `pip install -r requirements.lock` enables hybrid automatically.
See [deployment.md](deployment.md#bm25-only-vs-hybrid-dense-sizing).

**Why is there no database?**
Deliberately: a corpus JSON file plus an in-memory index means zero
infrastructure to run, back up or secure. The trade-off is single-process
state — see [deployment.md](deployment.md) for scaling notes.

## Deployment & privacy

**Can I deploy this for my team?**
Yes — Docker Compose on any VM, or the included Render blueprint. Before
exposing it beyond a trusted network, read
[security.md](security.md): prism's own token auth and rate limiting are
configured but not yet enforced, so put authentication in your reverse
proxy.

**Where does my data go?**
In rules-only mode: nowhere — everything runs on your server. With an LLM
key, the question and retrieved chunks are sent to that provider. Voice
audio stays in the browser. Telemetry is a local JSONL file and excludes
transcript text unless you set `LOG_TEXT=true`.

**Can different users see different documents?**
Not yet — one instance serves one corpus to everyone who can reach it.
Multi-corpus / per-user collections are on the [roadmap](roadmap.md).
Until then, run separate instances for separate sensitivity levels.

## Development

**How do I run the tests?**
`pip install pytest httpx` (plus the runtime deps), then `pytest -q` —
218 tests covering ingestion, transports, voice-live behaviour, the
verifier, sessions and hardening. CI runs them on Python 3.11 and 3.12.

**Can I call prism from my own app?**
Yes — `POST /ask` for one-shot cited answers, `GET /ask/stream` for SSE,
`WS /ws/stream/{session_id}` for full streaming. Interactive OpenAPI docs
are at `/api/docs` on any running instance.

**How do I contribute?**
See [../CONTRIBUTING.md](../CONTRIBUTING.md). The short version: citations
are sacred, degrade don't die, honest numbers, no secrets in the repo.
