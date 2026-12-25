"""shared_state.py — cross-replica rate limiting + ephemeral session uploads.

Single instance (default, slim image): everything is in-memory, exactly as
before — no new dependency. With REDIS_URL set *and* the optional `redis`
package installed (requirements-prod.txt only), two pieces of per-process
state move to Redis so replicas agree:

* rate limits — one counter per client key per window, shared by every
  replica, instead of each replica granting the full limit;
* ephemeral session uploads — the parsed documents behind a browser
  upload, so an upload made to replica A can be queried via replica B.

Redis is never on the critical path: a missing package, an unreachable
server, or a mid-flight Redis error degrades to the in-memory behaviour
(per-replica limits; uploads visible only to the replica that took them)
and never raises into a request. See docs/security.md for the threat
model this sits in.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Optional, Protocol

from app.config import get_settings
from app.observability import log_event


def connect_redis(url: str, *, event: str = "shared_state_redis_unavailable",
                  fallback: str = "in-memory shared state"):
    """Connect + ping, or return None. Same pattern as app/cache.py:
    optional import, 2s timeouts, decode_responses, degrade quietly."""
    try:
        import redis
    except ImportError:
        log_event(event, f"REDIS_URL set but `redis` package missing; {fallback}")
        return None
    try:
        client = redis.Redis.from_url(url, socket_connect_timeout=2,
                                      socket_timeout=2, decode_responses=True)
        client.ping()
        return client
    except Exception as e:
        log_event(event, f"redis unreachable ({e}); {fallback}")
        return None


def _resolve_client(redis_client, redis_url: str | None, *, event: str,
                    fallback: str):
    """Explicit client wins; redis_url=None means 'use settings';
    redis_url='' forces in-memory even if REDIS_URL is configured."""
    if redis_client is not None:
        return redis_client
    url = get_settings().redis_url.strip() if redis_url is None else redis_url.strip()
    if not url:
        return None
    return connect_redis(url, event=event, fallback=fallback)


# ── Rate limiting ────────────────────────────────────────────────────────

class RateLimiter(Protocol):
    name: str

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool: ...


class InMemoryRateLimiter:
    """Sliding-window per-key limiter (the original app/security.py logic,
    unchanged): timestamps of the last `window_s` are kept per key, so the
    limit is exact over any trailing window. Single process only."""

    name = "memory"

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        now = self._clock()
        with self._lock:
            bucket = self._hits[key]
            while bucket and now - bucket[0] > window_s:
                bucket.popleft()
            if len(bucket) >= limit:
                return False
            bucket.append(now)
            if len(self._hits) > 10000:  # bound memory under IP churn
                self._hits = {k: v for k, v in self._hits.items() if v}
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


class RedisRateLimiter:
    """Fixed-window limiter shared across replicas: INCR + EXPIRE in one
    pipeline (MULTI), key `prism:ratelimit:<window-bucket>:<key>`.

    Why fixed-window here when in-memory is sliding: one atomic counter
    per key/window is the cheapest correct-enough shared primitive (no
    Lua, no sorted set per client). The honest cost is the boundary
    effect — up to 2x the limit can pass across a window edge (limit at
    the end of one bucket + limit at the start of the next). The nominal
    limit is identical; only burst shape differs. Bucketing uses wall
    time (time.time) so replicas agree on bucket boundaries; clock skew
    between replicas shifts a client's window edge by the skew, nothing
    worse. EXPIRE is re-sent every hit, which only extends how long a
    spent bucket key lingers — bucket keys are never reused, so counting
    is unaffected, and a crash between INCR and EXPIRE cannot leak a
    TTL-less key because the pipeline is atomic.

    On any Redis error this fails open to a per-process
    InMemoryRateLimiter: requests keep flowing, still limited per
    replica, and shared counting resumes by itself once Redis answers.
    """

    name = "redis"

    def __init__(self, client, clock: Callable[[], float] = time.time) -> None:
        self._redis = client
        self._clock = clock
        self._fallback = InMemoryRateLimiter()
        self._error_logged = False

    @staticmethod
    def _key(key: str, bucket: int) -> str:
        safe = re.sub(r"\s+", "_", str(key))[:128] or "unknown"
        return f"prism:ratelimit:{bucket}:{safe}"

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        if limit <= 0:
            return False
        window = max(1.0, float(window_s))
        bucket = int(self._clock() // window)
        redis_key = self._key(key, bucket)
        try:
            pipe = self._redis.pipeline()
            pipe.incr(redis_key)
            pipe.expire(redis_key, int(window) + 1)
            count = pipe.execute()[0]
        except Exception as e:
            if not self._error_logged:  # once per outage, not per request
                log_event("ratelimit_redis_error",
                          f"redis rate limit failed ({e}); per-replica fallback")
                self._error_logged = True
            return self._fallback.allow(key, limit, window_s)
        self._error_logged = False
        return int(count) <= limit


def make_rate_limiter(redis_client=None,
                      redis_url: str | None = None) -> RateLimiter:
    """Redis-backed when a client is given or REDIS_URL is configured and
    reachable; in-memory otherwise. Never raises."""
    client = _resolve_client(
        redis_client, redis_url, event="ratelimit_redis_unavailable",
        fallback="in-memory rate limiting")
    return RedisRateLimiter(client) if client is not None else InMemoryRateLimiter()


# ── Ephemeral session uploads ────────────────────────────────────────────

class SessionUploadStore:
    """Parsed documents behind one session's browser upload.

    Docs are the list[dict] shape app/collections.py already consumes
    ({"doc_id", "title", "sections": [{"id", "heading", "body"}, ...]});
    stored as one JSON value per session under
    `prism:session-uploads:<session_id>` with a TTL (default: the session
    TTL), or in a bounded in-memory dict when Redis is absent.

    Only the *documents* are shared — each replica still chunks/indexes
    locally (BM25 build is cheap; the index itself is not serialised).
    Uploads stay ephemeral either way: TTL expiry, explicit delete on
    session clear, and the size guard below. They are never written to
    the named-collection store or pgvector.

    Failure behaviour mirrors the limiter: a Redis error on save keeps
    the docs in this process's memory (upload still works, just not
    cross-replica); load checks Redis first, then that local fallback;
    delete clears both. Nothing here raises for Redis reasons — the one
    deliberate raise is ValueError when docs are malformed or exceed
    max_bytes, so the caller can answer 413 instead of silently
    dropping an upload.
    """

    def __init__(self, redis_client=None, ttl_s: float | None = None,
                 max_bytes: int | None = None, max_sessions: int = 1000,
                 clock: Callable[[], float] = time.monotonic) -> None:
        cfg = get_settings()
        self._redis = redis_client
        self._ttl = cfg.session_ttl_s if ttl_s is None else float(ttl_s)
        self._max_bytes = (cfg.upload_max_total_bytes
                           if max_bytes is None else int(max_bytes))
        self._max_sessions = max(1, int(max_sessions))
        self._clock = clock
        # session_id -> (expires_at, json_payload); insertion-ordered.
        self._memory: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self._error_logged = False

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    name = backend  # alias matching SessionBackend.name style

    @staticmethod
    def _key(session_id: str) -> str:
        return f"prism:session-uploads:{session_id}"

    def _log_error_once(self, op: str, e: Exception) -> None:
        if not self._error_logged:
            log_event("session_upload_redis_error",
                      f"redis {op} failed ({e}); local-memory fallback")
            self._error_logged = True

    def save(self, session_id: str, docs: list[dict],
             ttl_s: float | None = None) -> int:
        """Store docs for a session; returns payload bytes stored.
        Raises ValueError if docs is not a list of dicts, is not
        JSON-serialisable, or exceeds max_bytes."""
        if not isinstance(docs, list) or not all(isinstance(d, dict) for d in docs):
            raise ValueError("session docs must be a list of document dicts")
        try:
            payload = json.dumps(docs, ensure_ascii=False)
        except (TypeError, ValueError) as e:
            raise ValueError(f"session docs are not JSON-serialisable: {e}") from e
        size = len(payload.encode("utf-8"))
        if size > self._max_bytes:
            raise ValueError(
                f"session upload is {size} bytes, over the {self._max_bytes}-byte limit")
        ttl = self._ttl if ttl_s is None else float(ttl_s)
        if self._redis is not None:
            try:
                self._redis.setex(self._key(session_id), max(1, int(ttl)), payload)
                self._error_logged = False
                with self._lock:  # a stale local copy must not shadow Redis
                    self._memory.pop(session_id, None)
                return size
            except Exception as e:
                self._log_error_once("save", e)
        self._save_memory(session_id, payload, ttl)
        return size

    def _save_memory(self, session_id: str, payload: str, ttl: float) -> None:
        now = self._clock()
        with self._lock:
            self._memory.pop(session_id, None)
            self._memory[session_id] = (now + ttl, payload)
            # Bound memory: drop expired first, then oldest.
            for sid in [s for s, (exp, _) in self._memory.items() if exp <= now]:
                del self._memory[sid]
            while len(self._memory) > self._max_sessions:
                self._memory.pop(next(iter(self._memory)))

    def load(self, session_id: str) -> Optional[list[dict]]:
        """Docs for the session, or None if absent/expired/unreadable."""
        if self._redis is not None:
            try:
                raw = self._redis.get(self._key(session_id))
                self._error_logged = False
                if raw:
                    docs = json.loads(raw)
                    return docs if isinstance(docs, list) else None
            except Exception as e:
                self._log_error_once("load", e)
        now = self._clock()
        with self._lock:
            item = self._memory.get(session_id)
            if item is None:
                return None
            expires, payload = item
            if expires <= now:
                del self._memory[session_id]
                return None
        try:
            docs = json.loads(payload)
        except ValueError:
            return None
        return docs if isinstance(docs, list) else None

    def append(self, session_id: str, docs: list[dict],
               ttl_s: float | None = None) -> list[dict]:
        """Merge docs into the session's existing upload (the append=True
        upload flow) and return the merged list. Load-then-save, so two
        replicas appending at the same instant are last-write-wins —
        acceptable for one user's own session; sequential appends from
        any replica accumulate correctly."""
        merged = (self.load(session_id) or []) + list(docs)
        self.save(session_id, merged, ttl_s=ttl_s)
        return merged

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._memory.pop(session_id, None)
        if self._redis is not None:
            try:
                self._redis.delete(self._key(session_id))
            except Exception as e:
                self._log_error_once("delete", e)


def make_session_upload_store(redis_client=None, redis_url: str | None = None,
                              ttl_s: float | None = None,
                              max_bytes: int | None = None) -> SessionUploadStore:
    """Redis-backed when a client is given or REDIS_URL is configured and
    reachable; in-memory otherwise. Never raises for Redis reasons."""
    client = _resolve_client(
        redis_client, redis_url, event="session_upload_redis_unavailable",
        fallback="in-memory session uploads")
    return SessionUploadStore(redis_client=client, ttl_s=ttl_s,
                              max_bytes=max_bytes)


_store: Optional[SessionUploadStore] = None
_store_url: Optional[str] = None


def get_session_upload_store() -> SessionUploadStore:
    """Process-wide store, (re)built if REDIS_URL changes. The connect
    attempt happens once per URL, not per request — if Redis is down at
    first use the store stays in-memory until restart or URL change,
    matching the query-cache/session-backend behaviour; a Redis that
    dies later is handled per-operation inside the store."""
    global _store, _store_url
    url = get_settings().redis_url.strip()
    if _store is None or url != _store_url:
        _store = make_session_upload_store(redis_url=url)
        _store_url = url
    return _store


def reset_session_upload_store() -> None:
    """Drop the cached singleton (tests / config reload)."""
    global _store, _store_url
    _store, _store_url = None, None
