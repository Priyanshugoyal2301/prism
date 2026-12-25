# Running prism in production

Production deployment artifacts, backup/restore, shutdown behaviour,
and an honest staging checklist. Scaling model and its caveats live in
[scaling.md](scaling.md); the simple demo deploys live in
[deployment.md](deployment.md).

## Artifacts

| Path | What it is |
|---|---|
| `docker-compose.prod.yml` | Single-host production shape: app (built from `Dockerfile`) + `pgvector/pgvector:pg16` + `redis:7-alpine`, healthchecks, named volumes, resource limits, `read_only`/`cap_drop` where feasible, app bound to loopback for a TLS reverse proxy. |
| `k8s/` | Namespace (restricted Pod Security), ConfigMap, `secret.example.yaml` (**template only — never apply**), app Deployment (probes, resources, security context), Service (sticky), HPA, Ingress (streaming timeouts, cookie affinity), Postgres StatefulSet + PVC + Services, Redis Deployment + PVC + Service, `kustomization.yaml`. |
| `docs/scaling.md` | Why replicas are sticky, warmup, HPA limits, pooling, and the code work needed for real horizontal scaling. |

### Single host (Compose)

```bash
cp .env.example .env
# In .env set at minimum:
#   POSTGRES_PASSWORD, REDIS_PASSWORD, APP_API_TOKEN  (long, random;
#     passwords URL-safe: [A-Za-z0-9._~-])
#   CORS_ORIGINS=https://your-frontend.example
#   LLM_API_KEY=...            (optional; blank = rules-only)
docker compose -f docker-compose.prod.yml up -d --build
curl -s http://127.0.0.1:8000/health
```

Compose fails fast if a required variable is unset. The app port is
bound to `127.0.0.1` by default: terminate TLS in a host reverse proxy
(Caddy/nginx/Traefik) and forward to it, with WebSocket upgrade and
SSE-friendly settings (no response buffering, long read timeouts —
mirror the Ingress annotations in `k8s/ingress.yaml`). Postgres and
Redis publish no ports; they are reachable only on the Compose
network.

`AUTH_MODE=token` is forced in the production Compose file and the
ConfigMap. In token mode every route except the public paths (`/`, `/health`, `/ready`, `/metrics`, `/auth/login`, and `/auth/register` — registration itself is disabled in token mode unless `ALLOW_REGISTRATION=true`)
requires the token (constant-time compare, fails closed if
`APP_API_TOKEN` is blank). `AUTH_MODE=open` is a public-demo mode:
anyone who can reach the server can query the corpus and spend your
LLM key. Do not run it on a private corpus.

### Kubernetes

```bash
# 1. Build and push the app image from this repo's Dockerfile, then set
#    it under images: in k8s/kustomization.yaml.
# 2. Replace prism.example.com in k8s/configmap.yaml (CORS_ORIGINS) and
#    k8s/ingress.yaml (host/TLS), and the ingress class if needed.
# 3. Create the Secret out-of-band (see k8s/secret.example.yaml for the
#    exact keys and a kubectl create secret example). The template is
#    deliberately excluded from kustomization.yaml.
kubectl apply -k k8s/
kubectl -n prism get pods,svc,ingress,hpa
```

Pods become Ready when `/ready` passes: corpus loaded and, when configured, pgvector pingable.

## Honest status of the moving parts

- **Image:** production build (`--build-arg REQUIREMENTS=requirements-prod.txt`)
  adds psycopg+pool, redis, gunicorn, pypdf and the dense stack;
  budget ≥ 2 GiB RAM per replica. Slim build stays BM25-only.
- **Postgres/pgvector:** provisioned; schema and adapter exist
  in-repo with mocked unit tests; **not load-tested against a live
  Postgres in CI**. `DATABASE_URL` routes dense retrieval through it
  (pooled, collection-scoped, FTS leg available). Stage it (schema
  apply via `python -m app.retrieval.pgvector init`, ingest `--to-db`,
  recall, latency at your corpus size) before relying on it.
- **Redis:** provisioned with AOF persistence; `REDIS_URL` shares
  sessions and the query cache across replicas (production image).
  With `REDIS_URL`, rate-limit counters and session uploads are
  shared across replicas too (fake-Redis tested; live proof pending).
- **Postgres/Redis in k8s are single-replica** (StatefulSet/Deployment
  + PVC). No replication, failover, or point-in-time recovery. For
  data you cannot lose, use managed services or operators and delete
  those manifests.
- **Telemetry** (`logs/telemetry.jsonl`) is per-pod/per-container and
  disposable in these artifacts. Ship stdout to your log aggregator;
  do not treat the logs volume as an archive. Keep `LOG_TEXT=false`
  (full transcript text is privacy-sensitive).

## Workers: uvicorn, and where gunicorn fits

The image runs uvicorn directly:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 \
  --proxy-headers --forwarded-allow-ips=127.0.0.1 \
  --ws-ping-interval 20 --ws-ping-timeout 20 \
  --timeout-graceful-shutdown 25
```

- **`--workers 1` is a correctness requirement**, not a tuning knob:
  sessions, collections, caches and the index are in-process. More
  workers = divergent state. Scale with containers/pods (sticky)
  until sessions move to Redis. See scaling.md.
- `--forwarded-allow-ips=127.0.0.1` trusts `X-Forwarded-*` only from
  loopback. Widening it to `*` lets anyone who can reach the app port
  spoof their source IP and dodge per-IP rate limits. Rate-limit
  identity separately honours `X-Forwarded-For` only when
  `TRUST_PROXY=true` (set that only behind a proxy you control, which
  appends the real client IP; the last hop is used).
- **gunicorn is not installed.** The usual production pattern
  (`gunicorn -k uvicorn.workers.UvicornWorker`) buys process
  supervision and worker recycling, but with `--workers 1` it adds a
  dependency and a master process for little gain here, and with
  `--workers N` it breaks session state exactly like uvicorn workers
  do. If you add it anyway: pin it in the requirements, keep workers
  at 1 per container, set `--timeout` well above your longest
  streaming turn (gunicorn's default 30s worker timeout will kill
  long WebSocket/SSE sessions), and re-test graceful shutdown.
  Container orchestrators already restart a dead uvicorn; that is the
  supervision story these artifacts rely on.

## Graceful shutdown

What happens on `docker compose down` / pod termination:

1. **Kubernetes:** the pod is removed from Service endpoints and the
   `preStop` hook sleeps 10s so the Ingress stops routing new
   connections; then SIGTERM is sent. `terminationGracePeriodSeconds`
   is 45s. **Compose:** SIGTERM directly, `stop_grace_period: 40s`.
2. **uvicorn** stops accepting new connections and waits up to
   `--timeout-graceful-shutdown 25` for in-flight HTTP/SSE/WebSocket
   work. Keep the ordering: preStop (10s) + graceful window (25s) <
   grace period (40–45s), or the orchestrator SIGKILLs mid-turn.
3. **App lifespan shutdown** closes the telemetry writer. There is no
   session draining or migration: live sessions on the terminating
   process end, and clients must reconnect (and re-ask; uploaded
   session documents are gone). This is a known limitation, not a
   bug to discover during an incident.
4. **Postgres** gets 60s to checkpoint and shut down cleanly; killing
   it hard means crash recovery on next start (WAL replay) and a
   longer, scarier restart. **Redis** gets 30s; with AOF
   `appendfsync everysec`, an unclean kill can lose ~1s of writes.

Test it in staging: start a streaming answer, terminate the pod/
container, and watch whether the turn completes and what the client
shows. Do not assume.

## Backup and restore

Back up what is actually stateful: Postgres, Redis, the corpus/
collections source files, and your `.env`/Secret values (in your
secret manager, not in git). The app image is rebuildable from the
repo; telemetry logs are disposable.

### Postgres (pg_dump / pg_restore)

Logical backup, Compose:

```bash
docker compose -f docker-compose.prod.yml exec -T postgres \
  pg_dump -U prism -d prism -Fc > prism-$(date +%F).dump
```

Kubernetes:

```bash
kubectl -n prism exec statefulset/postgres -- \
  pg_dump -U prism -d prism -Fc > prism-$(date +%F).dump
```

Restore into an empty database (destructive — stop the app first,
and rehearse on a scratch instance):

```bash
# Compose
docker compose -f docker-compose.prod.yml stop app
docker compose -f docker-compose.prod.yml exec -T postgres \
  pg_restore -U prism -d prism --clean --if-exists < prism-YYYY-MM-DD.dump
docker compose -f docker-compose.prod.yml start app
```

Notes:

- The pgvector extension must exist in the target before restoring
  vector columns: `CREATE EXTENSION IF NOT EXISTS vector;`
  (the schema file `app/retrieval/pgvector_schema.sql` does this;
  a `-Fc` dump also carries the extension if it was installed in the
  source database).
- `pg_dump` is a logical backup: fine at this scale, but restore
  time grows with data and there is no point-in-time recovery.
  For PITR you need WAL archiving (e.g. pgBackRest/Barman) or a
  managed Postgres — neither is in these artifacts.
- Schedule dumps off-host (object storage with versioning), encrypt
  them, and **test restores** on a calendar. An untested backup is a
  hope, not a backup.
- The corpus JSON is the source of truth for the in-memory index;
  version it (or its source documents) separately so a database
  restore is not your only copy of the documents.

### Redis

Redis here holds (once wired up) ephemeral session/rate-limit state,
so backup is about faster, warmer restarts, not durability of record:

```bash
# Trigger a snapshot, then copy the data volume contents off-host.
docker compose -f docker-compose.prod.yml exec redis \
  sh -c 'redis-cli -a "$REDIS_PASSWORD" --no-auth-warning BGSAVE'
# AOF + RDB files live in the prism-redis-data volume (/data).
# Kubernetes: same BGSAVE via kubectl exec, files on the redis-data PVC.
```

Restore = stop Redis, place `appendonlydir/` (and/or `dump.rdb`) in
the data directory with correct ownership (uid/gid 999), start Redis,
verify with `redis-cli ping` and a key count. With AOF enabled, Redis
replays the AOF on startup; expect the last ~1s of writes to be
missing after an unclean shutdown. Decide in advance whether losing
all sessions (cold Redis) is acceptable — today it is the only
behaviour, since sessions are in app memory anyway.

### Secrets and config

- `.env` (Compose) and the `prism-secrets` Secret (k8s) are the
  deployment. Store them in a secret manager / sealed-secrets flow,
  rotate `APP_API_TOKEN`, database/Redis passwords and the LLM key
  on a schedule and on any suspected leak, and remember
  `DATABASE_URL`/`REDIS_URL` embed the passwords — rotate them
  together.
- Rotating `POSTGRES_PASSWORD` in the Secret does **not** change the
  password inside an already-initialised Postgres volume; run
  `ALTER USER prism WITH PASSWORD '...'` (or recreate the volume)
  and update every consumer in the same change window.

## Resource sizing (starting points, then measure)

| Component | Request/reservation | Limit | Notes |
|---|---|---|---|
| App (BM25 slim) | 250m CPU, 512 MiB | 1 CPU, 1 GiB | Dense image: ≥ 2 GiB, raise both. |
| Postgres | 250m CPU, 512 MiB | 1 CPU, 1 GiB | HNSW index build is memory-hungry; watch it at ingest time. |
| Redis | 100m CPU, 256 MiB | 500m CPU, 512 MiB | `maxmemory 384mb`, `noeviction`: writes fail rather than silently evicting sessions. Size to session count × session size once wired up. |

These are starting points from the demo-scale profile, not measured
production sizing. Load-test with your corpus and concurrency
(`bench/` replays; then real clients) and adjust requests to observed
steady state — the HPA's utilisation math is only as honest as the
requests.

## Staging checklist (honest)

Do not call it production until each box is checked **in an
environment that resembles production** (same image, same corpus size,
same auth mode):

- [ ] Image built from this repo, pushed to your registry, pinned by
      tag/digest in `kustomization.yaml` (or Compose `image:`).
- [ ] Real secrets created out-of-band; `secret.example.yaml` never
      applied; no credential in git; rotation procedure written down.
- [ ] `AUTH_MODE=token` verified: unauthenticated request rejected,
      token request succeeds, blank-token startup fails closed.
- [ ] `CORS_ORIGINS` is your real frontend origin; `LOG_TEXT=false`,
      `DEBUG_ADMIN=false` confirmed in the running environment.
- [ ] TLS terminates at the proxy/Ingress; app port not publicly
      reachable; `--forwarded-allow-ips` trust boundary understood.
- [ ] `/health` body checked (`corpus_loaded: true`, expected
      `index_chunks`), not just HTTP 200.
- [x] `GET /ready` implemented (corpus + pgvector ping); probe passing in staging.
