# Configuration reference

prism is configured entirely through environment variables, loaded from a
`.env` file in the working directory if present (`app/config.py`, via
pydantic-settings). **Every variable has a working default** — with no
`.env` at all, prism serves the bundled demo corpus in rules-only mode.

```bash
cp .env.example .env   # then edit; .env is git-ignored, never commit it
```

Variable names are case-insensitive. Unknown variables are ignored.
Restart the server after changing configuration.

## The short list

Most deployments only ever touch these:

| Variable | Default | What it does |
|---|---|---|
| `CORPUS_PATH` | `data/corpus` | Corpus JSON file, or folder of corpus files, to serve |
| `LLM_API_KEY` | _(blank)_ | Blank = rules-only extractive answers, no external calls |
| `LLM_PROVIDER` | `openai` | `openai` (any OpenAI-compatible API) or `gemini` |
| `CORS_ORIGINS` | demo + localhost | Comma-separated browser origins allowed to call the API |
| `LOG_TEXT` | `false` | Log full transcript text — local debugging only |

## LLM provider

| Variable | Default | Notes |
|---|---|---|
| `LLM_API_KEY` | _(blank)_ | Blank switches the whole pipeline to rules-only mode |
| `LLM_PROVIDER` | `openai` | `openai` or `gemini` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint works (Groq, Mistral, Ollama, Gemini's OpenAI shim, …) |
| `LLM_CONTROLLER_MODEL` | `gpt-4o-mini` | Small/fast model for controller & decomposition |
| `LLM_SYNTHESIZER_MODEL` | `gpt-4o` | Model that writes the final answer |
| `LLM_TIMEOUT_S` | `30.0` | Per-request timeout |
| `LLM_MAX_RETRIES` | `2` | Retries on transient provider errors |

For Gemini via AI Studio, set `LLM_PROVIDER=gemini` and Gemini model names
(e.g. `gemini-2.0-flash` / `gemini-2.5-flash`); see the commented block in
`.env.example`.

## Corpus & retrieval

| Variable | Default | Notes |
|---|---|---|
| `CORPUS_PATH` | `data/corpus` | File or folder; custom corpora come from `python -m app.ingest` |
| `INDEX_CACHE_PATH` | `.index_cache` | Where the built index is cached |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense retrieval model (needs `sentence-transformers`) |
| `FAISS_INDEX_TYPE` | `flat` | `flat` (exact) or `hnsw` (approximate, for large corpora) |
| `BM25_K1` | `1.5` | BM25 term-frequency saturation |
| `BM25_B` | `0.75` | BM25 length normalisation |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `TOP_K_RETRIEVAL` | `20` | Candidates fetched per sub-query |
| `TOP_K_RERANK` | `4` | Chunks kept per sub-query after fusion/rerank |
| `RERANK_ENABLED` | `false` | Cross-encoder reranking on/off |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `CHUNK_SIZE_TOKENS` | `300` | Chunk size when indexing corpus sections |
| `CHUNK_OVERLAP_TOKENS` | `40` | Overlap between adjacent chunks |

Dense retrieval only activates when `sentence-transformers` and `faiss-cpu`
are installed (`pip install -r requirements.lock`); otherwise prism runs
BM25-only and logs that at startup. The slim deploy image
(`requirements-deploy.txt`) deliberately omits them to fit 512 MB RAM.

Note: ingest-time chunking is controlled by the CLI flags
(`--chunk-words` / `--overlap-words`, defaults 300/40), not by
`CHUNK_SIZE_TOKENS`.

## Controller & decomposer

| Variable | Default | Notes |
|---|---|---|
| `CONTROLLER_DEBOUNCE_S` | `0.4` | Coalesce rapid transcript chunks |
| `CONTROLLER_SIMILARITY_THRESHOLD` | `0.92` | Skip re-retrieval if text barely changed |
| `CONTROLLER_MIN_TOKENS` | `8` | Minimum tokens before first retrieval |
| `CONTROLLER_DRIFT_THRESHOLD` | `0.15` | Embedding-drift "settledness" signal |
| `CONTROLLER_USE_LLM_FALLBACK` | `false` | LLM classifier for ambiguous controller decisions |
| `DECOMPOSER_MAX_SUBQUERIES` | `4` | Cap on parallel sub-queries per question |
| `DECOMPOSER_ORTHOGONALITY_THRESHOLD` | `0.85` | Merge sub-queries more similar than this |

## Grounding & sessions

| Variable | Default | Notes |
|---|---|---|
| `GROUNDING_COSINE_THRESHOLD` | `0.35` | Minimum embedding similarity for a claim to count as supported |
| `GROUNDING_LEXICAL_THRESHOLD` | `0.20` | Minimum lexical overlap for claim support |
| `SESSION_TTL_S` | `1800` | Session lifetime in seconds |
| `SESSION_MAX_CONCURRENT` | `100` | Maximum simultaneous sessions |

Raising the grounding thresholds makes the verifier stricter (more claims
flagged uncertain or dropped); lowering them trusts the synthesiser more.
The defaults are the tested configuration.

## Security & limits

| Variable | Default | Notes |
|---|---|---|
| `AUTH_MODE` | `open` | `open` or `token` — see the warning below |
| `APP_API_TOKEN` | _(blank)_ | Bearer/`X-API-Key` token required when `AUTH_MODE=token` (fails closed if blank) |
| `DEBUG_ADMIN` | `false` | Enables `GET /session/{id}/state`; keep off in production |
| `ADMIN_TOKEN` | _(blank)_ | Admin endpoints + sample-library mutation + provisioning accounts when registration is closed |
| `ALLOW_REGISTRATION` | _(unset)_ | Public self-registration. Unset = on in open mode, off in token mode. `true`/`false` forces it |
| `TRUST_PROXY` | `false` | Honour `X-Forwarded-For` (last hop) for per-IP rate limits. Only behind a proxy you control |
| `CORS_ORIGINS` | `https://priyanshugoyal2301.github.io,http://localhost:8000,http://127.0.0.1:8000` | Comma-separated; `"*"` only for local experiments |
| `MAX_CHUNK_LENGTH` | `2000` | Max characters per transcript chunk / question (enforced) |
| `RATE_LIMIT_CHUNKS_PER_SEC` | `20` | Per-session WebSocket chunk rate (enforced) |
| `RATE_LIMIT_SESSIONS_PER_MIN` | `30` | Reserved; session count is capped by `SESSION_MAX_CONCURRENT` |
| `RATE_LIMIT_REQUESTS_PER_MIN` | `60` | Pipeline requests per IP per minute (enforced, 429 past it) |
| `MAX_REQUEST_BYTES` | `65536` | Largest HTTP request body accepted (413 past it) |

> `AUTH_MODE=open` (default) is a **public demo mode**: anyone who can
> reach the server can query the corpus. For private documents or an LLM
> key, set `AUTH_MODE=token` and a long random `APP_API_TOKEN` — enforced
> (constant-time compare) on every route except the public paths (`/`, `/health`, `/ready`, `/metrics`, `/auth/login`, and `/auth/register` — registration itself is disabled in token mode unless `ALLOW_REGISTRATION=true`), across
> HTTP, SSE and WebSocket, failing closed if the token is blank.
> `ADMIN_TOKEN` is reserved and currently unused. See
> [security.md](security.md).

## Observability

| Variable | Default | Notes |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Server log verbosity |
| `LOG_TEXT` | `false` | Log full transcript text (local debug only; privacy-sensitive) |
| `TELEMETRY_LOG_PATH` | `logs/telemetry.jsonl` | Structured per-stage events |
| `APP_VERSION` | `0.1.0` | Reported by `GET /health` and the OpenAPI docs |

## Known no-ops

`SYNTHESIS_STREAM_TOKENS` appears in `.env.example` but is not read by the
current code; setting it has no effect. It is kept in the template for
compatibility and will either be wired up or removed.

## Example: self-hosted, own documents, LLM on

```bash
# .env
CORPUS_PATH=data/corpus/custom_corpus.json
LLM_API_KEY=<your key>
CORS_ORIGINS=https://docs.example.com
LOG_TEXT=false
DEBUG_ADMIN=false
```


## Collections, upload, vector store

| Variable | Default | Meaning |
|---|---|---|
| `COLLECTIONS_DIR` | `data/collections` | Named collection JSON files loaded at startup |
| `COLLECTION_TOKENS` | _(blank)_ | `name:token,...` per-collection shared secrets; admin token always works |
| `DATABASE_URL` | _(blank)_ | Postgres+pgvector store; blank = in-memory index |
| `UPLOAD_MAX_FILES` | `10` | Files per browser upload |
| `UPLOAD_MAX_FILE_BYTES` | `2097152` | Per-file upload cap (2 MB) |
| `UPLOAD_MAX_TOTAL_BYTES` | `8388608` | Total upload cap (8 MB) |
