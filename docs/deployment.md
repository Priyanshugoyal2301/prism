# Deployment

prism is a single FastAPI process serving both the API and the console UI.
There is no database to provision and no build step for the frontend: the
corpus is a JSON file, the index is built in memory at startup.

## Option 1 — Docker Compose (recommended)

```bash
git clone https://github.com/Priyanshugoyal2301/prism.git
cd prism
docker compose up --build
# open http://localhost:8000
```

The image (`Dockerfile`) is Python 3.11-slim, runs as a non-root user, and
installs the slim BM25-only dependency set (`requirements-deploy.txt`) so it
fits small instances. It exposes port 8000 (or `$PORT` when the platform
injects one) and health-checks `GET /health`.

To serve your own documents in Docker:

```bash
python -m app.ingest my_docs/        # writes data/corpus/custom_corpus.json
```

then set `CORPUS_PATH=/app/data/corpus/custom_corpus.json` in
`docker-compose.yml` (the corpus folder is already mounted read-only) and
restart. Set `LLM_API_KEY` in your shell environment or a `.env` file next
to the compose file if you want LLM synthesis; blank means rules-only.

## Option 2 — Render (free tier, how the demo runs)

The repo ships a Render blueprint, `render.yaml`:

1. Render dashboard → **New → Blueprint** → pick this repository.
2. Deploy. The service (`prism-rag`) builds from the same `Dockerfile`,
   health-checks `/health`, and runs rules-only unless you set
   `LLM_API_KEY` in the dashboard.
3. Update `CORS_ORIGINS` if you host the frontend on a different origin.

Free-tier realities, stated plainly: 512 MB RAM (hence BM25-only — dense
retrieval needs more), and the instance sleeps after ~15 minutes idle, so
the first request can take ~50 s to wake. That cold start is a hosting
property, not prism latency: retrieval itself is sub-millisecond at demo
corpus size. The public demo at https://prism-rag.onrender.com runs exactly
this setup.

## Option 3 — plain Python (any VM / your laptop)

```bash
python -m venv .venv && source .venv/bin/activate
pip install fastapi "uvicorn[standard]" websockets pydantic pydantic-settings \
            rank-bm25 numpy httpx structlog
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

For production behind a reverse proxy, the Docker image's command is a good
template:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 \
  --proxy-headers --forwarded-allow-ips=127.0.0.1 \
  --ws-ping-interval 20 --ws-ping-timeout 20
```

Keep `--workers 1`: sessions and the index live in process memory, so
multiple workers would each hold a divergent copy. Scale by running
separate instances behind a load balancer with sticky sessions, or wait for
the persistent-store work on the [roadmap](roadmap.md).

## BM25-only vs hybrid (dense) sizing

| | BM25-only (default image) | Hybrid (+ dense) |
|---|---|---|
| Install | `requirements-deploy.txt` | `requirements.lock` (adds `sentence-transformers`, `faiss-cpu`, torch) |
| RAM | Fits 512 MB free tiers | Needs well over 512 MB; give it ≥ 2 GB |
| Matching | Exact terms, names, numbers | + meaning-based matches for paraphrases |
| Startup | Seconds | Model download/load on first run |
| Measured (642 chunks) | p50 0.68 ms | not measured with BGE loaded |

prism detects the dense packages at startup and enables hybrid search
automatically; the startup log states which mode is active. There is no
flag to flip.

## Configuration in production

Set environment variables on the platform (never commit a `.env`):
at minimum review `CORPUS_PATH`, `LLM_API_KEY` (if used), `CORS_ORIGINS`
(your real frontend origin), `LOG_TEXT=false` and `DEBUG_ADMIN=false`.
Full reference: [configuration.md](configuration.md). Before exposing an
instance to the public internet, read the hardening checklist in
[security.md](security.md) — in particular, set `AUTH_MODE=token` with a
long random `APP_API_TOKEN` for private documents or an LLM key, and keep
the built-in rate limits on.

## Verifying a deployment

```bash
curl -s https://your-instance.example/health
# {"status":"ok","rules_only_mode":true,"corpus_loaded":true,
#  "index_chunks":642,"version":"0.1.0"}

curl -s https://your-instance.example/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the late fee at the library?"}'
```

`corpus_loaded: false` or `index_chunks: 0` means `CORPUS_PATH` didn't
resolve — check the startup log, which prints the corpus path and chunk
count it built.

## Updating

Pull, rebuild, restart. The corpus JSON and your `.env` are untouched by
code updates; re-run `python -m app.ingest` only when your source documents
change. Release notes: [../CHANGELOG.md](../CHANGELOG.md).


## Optional: pgvector persistent store

For corpora past ~50k chunks or multi-instance deployments:

```bash
pip install 'psycopg[binary]'
psql "$DATABASE_URL" -f app/retrieval/pgvector_schema.sql
DATABASE_URL=postgresql://user:pass@host/db uvicorn app.main:app --port 8000
```

The adapter (`app/retrieval/pgvector.py`) upserts chunks+embeddings by
`(collection, chunk_id)` and answers dense kNN with HNSW cosine search;
BM25 stays in-process and RRF fusion is unchanged. With `DATABASE_URL`
unset, prism uses the in-memory index exactly as before — the right
default on free-tier hosting. **Honest status:** schema, adapter and
mocked unit tests ship in-repo; it has not been load-tested against a
live Postgres in CI, so stage it (index build time, recall, latency at
your corpus size) before relying on it in production.
