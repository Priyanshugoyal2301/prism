# Scaling prism

How prism scales today, what the production artifacts in this repo do
and do not give you, and the order in which to fix the gaps. Read this
before raising replicas, trusting the HPA, or promising anyone an SLA.

Companion: [production.md](production.md) (deploy, backup, shutdown,
staging checklist), [deployment.md](deployment.md) (simple deploys).

## The one fact that shapes everything

prism is a stateful in-process system:

- **Sessions live in process memory** (`app/synthesis/session.py`).
  Controller state, per-session retrieval caches and uploaded
  session documents are likewise per-process.
- **The BM25 index is built in memory at startup** from `CORPUS_PATH`,
  in every process, every time.
- **Named collections are loaded from a local directory**
  (`COLLECTIONS_DIR`) at startup; uploads mutate in-memory state.
- **Rate limits are per-process by default** (per IP / per session, in
  memory); with `REDIS_URL` set (production image) counters and
  session uploads are shared across replicas.

Consequences:

1. **Exactly 1 uvicorn worker per container/pod.** A second worker is
   a second, divergent copy of sessions and index; requests would
   alternate between them and sessions would appear to vanish. The
   Compose file and the Kubernetes Deployment both pin `--workers 1`.
   Scale by adding containers/pods, never workers.
2. **Replicas are not interchangeable for a live session.** A client
   whose WebSocket or follow-up requests land on a different pod than
   the one holding its session loses that session's context (and any
   documents uploaded into it).
3. **Every replica pays index warmup** (below) and holds a full copy
   of the index in RAM. Replica count × corpus size is your memory
   bill.

## What is provisioned vs. what is wired up

The production artifacts (`docker-compose.prod.yml`, `k8s/`) provision
Postgres+pgvector and Redis alongside the app. Be clear-eyed about
the current wiring:

| Piece | Provisioned | Used by current code? |
|---|---|---|
| Postgres + pgvector | Yes (Compose service, k8s StatefulSet) | Partially. `DATABASE_URL` routes dense retrieval through pgvector (HNSW kNN + FTS leg, pooled connections, collection-scoped SQL); ingest with `python -m app.ingest <folder> --to-db`. Build the production image (`--build-arg REQUIREMENTS=requirements-prod.txt`) for psycopg+dense deps, and stage against live Postgres first — fake-DB tested, not yet load-tested at 50k+ chunks. BM25 stays in-process either way. |
| Redis | Yes (Compose service, k8s Deployment, AOF on) | **Yes, with the production image.** `REDIS_URL` moves sessions (answer versions/claim graph) and the query cache to Redis, so replicas can serve each other's sessions, and rate-limit counters + session uploads are shared too. Slim image has no redis client and degrades to in-memory. |
| `GET /ready` | Referenced by the k8s readiness probe | **Yes.** `/ready` returns 200 only when the corpus is loaded and pgvector (if configured) pings; `/health` is liveness + backend report. |
| gunicorn | Mentioned in production.md | **No.** Not in the image; uvicorn runs directly. |

None of this is hidden in fine print on purpose: the Compose file,
the manifests and production.md each repeat the relevant caveat where
you would otherwise trip over it.

## Vertical scaling (do this first)

For a single corpus and modest concurrency, one bigger instance is
simpler and cheaper than replicas:

- **BM25-only (default slim image):** fits in 512 MiB **at demo scale**
  (642 chunks); the production artifacts request 512 MiB and limit
  1 GiB / 1 CPU. Measured numbers below show peak RSS ≈ 749 MiB at
  25k chunks and ≈ 2.8 GiB at 100k — size RAM from the measured table,
  not from the demo. Retrieval at demo scale is sub-millisecond; the
  CPU cost is tokenisation, fusion, verification and (if enabled)
  waiting on the LLM.
- **Hybrid dense:** needs the full dependency set
  (`requirements.lock`: sentence-transformers, FAISS, torch) and
  **≥ 2 GiB RAM**; raise Compose limits / k8s requests+limits before
  switching, or the process OOMKills during model load.
- **Corpus growth** is the real vertical pressure: the in-memory
  index grows with chunk count in every replica. Past roughly tens of
  thousands of chunks, move dense retrieval to pgvector (staged, see
  production.md) and watch BM25 memory; there is no sharding.

Measure before scaling: `GET /metrics` reports turn/retrieval counts
and average TTFT/E2E; the bench scripts (`bench/`) replay streams
offline. Latency numbers from the demo corpus do not transfer to your
corpus — re-measure at your chunk count.

## Horizontal scaling today: sticky replicas

What the artifacts give you now:

- **Compose:** one app container. To run several on one host, copy the
  `app` service (or use `--scale` with the port mapping removed) and
  put a load balancer in front with sticky sessions. Nothing in the
  Compose file does this for you.
- **Kubernetes:** Deployment (2 replicas), Service with `ClientIP`
  affinity, Ingress with cookie affinity, HPA (2–6, CPU/memory).

Sticky routing, honestly:

- **WebSocket connections are naturally pinned** for their lifetime —
  the connection itself is the stickiness. The problem is reconnects
  and the HTTP/SSE fallback paths, which can land on a different pod
  and find no session.
- **Ingress cookie affinity** sticks browsers that accept cookies.
  Non-browser clients, cookie-less health checks and clients behind
  shared NATs are not reliably stuck.
- **Service `ClientIP` affinity** sees the immediate peer. Behind an
  Ingress that is usually the ingress controller, so affinity can
  collapse to "everyone sticks to one pod" or distribute unevenly.
  It is kept as a second layer, not a guarantee.
- **Pod restarts and rollouts drop sessions** on that pod regardless
  of stickiness. Graceful shutdown (production.md) lets in-flight
  turns finish; it cannot migrate a live session. Clients must
  handle reconnect-and-re-ask.
- **Uploads/collections diverge:** a collection created on pod A is
  invisible on pod B (each pod even has its own collections volume in
  the manifests). Until collections live in a shared store, treat
  multi-replica upload/collection features as broken-by-design and
  either pin those clients or disable the feature.
- **Without Redis, rate limits multiply by replica count**
  (per-process counters); with `REDIS_URL` they are shared.
  `SESSION_MAX_CONCURRENT` is per pod. Set them with the replica
  count in mind; a determined client can also dodge a per-IP limit by
  landing on different pods when stickiness fails.

## Index warmup and rollouts

Every new process rebuilds the index from `CORPUS_PATH` before it can
answer well (plus model download/load on a dense image, unless the
model is baked into the image or cached on a volume). Therefore:

- The k8s **startup probe** allows ~5 minutes of warmup; the
  **readiness probe** is what keeps a warming pod out of rotation —
  which is exactly why `/ready` must mean "index loaded", not just
  "process up". `/health` returns 200 with `corpus_loaded: false`,
  so it cannot distinguish warming from broken.
- Rollouts use `maxUnavailable: 0, maxSurge: 1`: capacity never dips,
  but old-pod sessions still drop when the old pod terminates.
  Deploy at low-traffic times until sessions are externalised.
- **Scale-up is not instant capacity.** An HPA-added pod contributes
  nothing until warmup + readiness pass. For predictable spikes,
  pre-scale (`kubectl scale`) ahead of time.
- Keep the corpus identical across replicas (same image or same
  mounted corpus version). Mixed corpus versions during a rollout
  mean the same question can cite different documents depending on
  the pod — another reason readiness should report corpus identity.

## The HPA, with eyes open

`k8s/hpa.yaml` scales 2–6 replicas on CPU 70% / memory 80% (needs
metrics-server). Limits of that signal here:

- Idle WebSocket sessions cost little CPU but pin memory and cannot
  be drained without dropping them; CPU-based scale-down can kill
  pods full of quiet-but-live sessions. Hence the slow scale-down
  (10-minute stabilisation, 1 pod per 5 minutes).
- Memory utilisation includes the index, which does not shrink under
  load; a large corpus can sit permanently near the memory target
  and pin replicas at max. If that happens, raise requests to match
  reality rather than fighting the HPA.
- Better future signals: active sessions, in-flight turns, retrieval
  queue depth — exposed as custom/external metrics from `/metrics` (Prometheus text; JSON aggregates at `/metrics.json`).
  CPU alone is not a session metric.

## Connection pooling

- **Postgres:** psycopg_pool per process (`DB_POOL_MIN`/`DB_POOL_MAX`,
  statement timeout `DB_STATEMENT_TIMEOUT_MS`). Total connections =
  replicas x workers x pool max; keep per-process pool small (single
  digits) and put **PgBouncer** (transaction mode) in front before
  replica counts grow. Verify prepared-statement behaviour under
  PgBouncer transaction mode in staging.
- **Redis:** one client per process; sessions + query cache are small
  JSON values with TTLs. Ceiling is command throughput / hot keys.
- **LLM provider:** outbound HTTP is the real concurrency limit when
  synthesis is on; keep `LLM_MAX_RETRIES` low during outages.

## What is wired vs what still needs staging

Done in code (unit/fake-DB tested): `/ready`, Redis sessions + query
cache, pgvector dense + FTS hybrid with pooling, Prometheus `/metrics`,
per-collection API keys, audit log, graceful shutdown, warmup.

Still staging-only (no live Postgres/Redis/cluster in CI): pgvector
recall/latency at 50k+ chunks, PgBouncer behaviour, Redis failover,
k8s manifests against a real cluster. Shared rate limiting and
cross-replica session uploads are wired via Redis (fake-Redis tested);
their live behaviour joins the staging proof.

Describe it accurately: *stateless-ish replicas behind sticky WS
routing, shared sessions/cache/vector store; load proof pending.*

## Measured BM25 scale numbers

Measured 25 December 2026 with `bench/scale.py`
(`python bench/scale.py 5000 25000 100000`); raw output in
`bench/scale_results.json`. Re-run it on your own hardware before
quoting these numbers for a deployment decision.

| Chunks | Index build | Indexing rate | Query p50 | Query p95 | Query p99 | Peak RSS | tracemalloc peak |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 3.3 s | 1,506 chunks/s | 7.7 ms | 10.6 ms | 12.6 ms | 193 MiB | 62 MiB |
| 25,000 | 23.9 s | 1,048 chunks/s | 52.7 ms | 76.3 ms | 104.8 ms | 749 MiB | 310 MiB |
| 100,000 | 78.5 s | 1,274 chunks/s | 202.3 ms | 280.0 ms | 316.2 ms | 2,862 MiB | 1,234 MiB |

Method:

- **Corpus:** deterministic synthetic chunks generated by
  `bench/scale.py` (fixed seed): templated documents across 12 domains
  (HR, IT, finance, travel, support, facilities, security, engineering,
  sales, logistics, healthcare, manufacturing) with Zipf-weighted domain
  vocabulary, shared generic terms, place names, numeric thresholds and
  a long tail of rare codenames, so term postings are not degenerate.
  Average chunk length ~159 words; indexed vocabulary grew from 4,823
  terms at 5k chunks to 18,057 at 100k.
- **Index:** the real `app.retrieval.bm25.BM25Index` build path
  (tokenisation with title/heading weighting + `BM25Okapi`
  construction). Build time excludes corpus generation.
- **Queries:** 120 distinct queries drawn from the corpus vocabulary
  (question and keyword shapes, 2–4 content terms), one full warm-up
  pass, then 3 timed rounds (360 samples per size), `top_k=20`, every
  query returning a full 20 hits. Percentiles are linear-interpolated.
- **Memory:** each size ran in a fresh subprocess. Peak RSS is the
  process peak (`resource.getrusage` `ru_maxrss`, includes interpreter
  and libraries); tracemalloc peak covers Python allocations for the
  corpus plus index from generation through the query rounds.

What the numbers say:

- **Query latency grows roughly linearly with chunk count**
  (~2 ms of p50 per 1,000 chunks here): `rank_bm25` scores every chunk
  for every query term, so there is no sub-linear shortcut. At 100k
  chunks a single BM25 query costs ~200 ms p50 before fusion,
  verification or synthesis — budget for that, or move the sparse leg
  to a real inverted index (e.g. Postgres FTS, which the pgvector path
  already uses) at that scale.
- **Memory is the tighter constraint.** Peak RSS was ~749 MiB at 25k
  chunks and ~2.8 GiB at 100k — i.e. the 512 MiB request / 1 GiB limit
  in the production artifacts (see "Vertical scaling" above) only
  covers BM25 corpora up to roughly the low tens of thousands of
  chunks, per replica. Raise requests to match your chunk count.
- **Warmup is minutes, not seconds, at 100k:** 78.5 s of index build
  on this machine, inside the ~5-minute startup-probe allowance but
  paid by every replica on every rollout.

Caveats, plainly: synthetic corpus (real corpora have different term
distributions, chunk lengths and vocabulary growth, so absolute numbers
will differ); BM25-only (no dense leg, fusion, verification, synthesis
or network); single process, no concurrency — concurrent queries share
one CPU-bound process; measured on one shared VM, so treat the figures
as order-of-magnitude, not as an SLA. The shape of the curves
(linear latency, linear memory, ~1.0–1.5k chunks/s indexing) is the
durable part.
