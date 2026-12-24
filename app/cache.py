"""cache.py — TTL LRU query cache, optionally shared via Redis.

In-memory by default (single instance). With REDIS_URL set and the
optional `redis` package installed, entries are JSON in Redis so every
replica shares repeated-query hits; values must be JSON-serialisable
(FusedResults is stored via model_dump). Redis failures degrade to
cache-miss, never to a failed answer.
"""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any, Optional

from app.config import get_settings
from app.observability import get_metrics, log_event


class QueryCache:
    def __init__(self, ttl_s: float | None = None,
                 max_entries: int | None = None, redis_client=None) -> None:
        cfg = get_settings()
        self._ttl = cfg.query_cache_ttl_s if ttl_s is None else ttl_s
        self._max = cfg.query_cache_max_entries if max_entries is None else max_entries
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._redis = redis_client
        if self._redis is None and cfg.redis_url.strip():
            self._redis = _connect_redis(cfg.redis_url.strip())

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "memory"

    def get(self, key: str):
        if self._ttl <= 0 or self._max <= 0:
            return None
        if self._redis is not None:
            try:
                raw = self._redis.get(f"prism:qcache:{key}")
                if raw is not None:
                    get_metrics().inc("prism_cache_hits_total", backend="redis")
                    return json.loads(raw)
                get_metrics().inc("prism_cache_misses_total", backend="redis")
                return None
            except Exception as e:  # degrade, never fail the answer
                log_event("cache_redis_error", f"redis get failed: {e}")
                return None
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                get_metrics().inc("prism_cache_misses_total", backend="memory")
                return None
            expires, value = item
            if now > expires:
                del self._store[key]
                get_metrics().inc("prism_cache_misses_total", backend="memory")
                return None
            self._store.move_to_end(key)
            get_metrics().inc("prism_cache_hits_total", backend="memory")
            return value

    def put(self, key: str, value: Any) -> None:
        if self._ttl <= 0 or self._max <= 0:
            return
        if self._redis is not None:
            try:
                payload = value.model_dump() if hasattr(value, "model_dump") else value
                self._redis.setex(f"prism:qcache:{key}", int(self._ttl),
                                  json.dumps(payload, default=str))
            except Exception as e:
                log_event("cache_redis_error", f"redis set failed: {e}")
            return
        with self._lock:
            self._store[key] = (time.monotonic() + self._ttl, value)
            self._store.move_to_end(key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)

    def clear_prefix(self, prefix: str) -> int:
        removed = 0
        if self._redis is not None:
            try:
                for key in self._redis.scan_iter(match=f"prism:qcache:{prefix}*"):
                    self._redis.delete(key)
                    removed += 1
            except Exception:
                pass
            return removed
        with self._lock:
            for key in [k for k in self._store if k.startswith(prefix)]:
                del self._store[key]
                removed += 1
        return removed

    def clear_containing(self, needle: str) -> int:
        if self._redis is not None:
            return self.clear_prefix("") if False else self._clear_redis_match(f"*{needle}*")
        with self._lock:
            keys=[k for k in self._store if needle in k]
            for k in keys: del self._store[k]
            return len(keys)

    def _clear_redis_match(self, pattern: str) -> int:
        removed=0
        try:
            for key in self._redis.scan_iter(match=f"prism:qcache:{pattern}"):
                self._redis.delete(key); removed+=1
        except Exception:
            pass
        return removed

    # dict-like compatibility for callers/tests
    def __setitem__(self, key, value): self.put(key, value)
    def __getitem__(self, key):
        value = self.get(key)
        if value is None: raise KeyError(key)
        return value
    def __contains__(self, key): return self.get(key) is not None

    def __len__(self) -> int:
        return len(self._store)


def _connect_redis(url: str):
    try:
        import redis
    except ImportError:
        log_event("cache_redis_unavailable",
                  "REDIS_URL set but `redis` package missing; in-memory cache")
        return None
    try:
        client = redis.Redis.from_url(url, socket_connect_timeout=2,
                                      socket_timeout=2, decode_responses=True)
        client.ping()
        return client
    except Exception as e:
        log_event("cache_redis_unavailable", f"redis unreachable ({e}); in-memory cache")
        return None


_cache: Optional[QueryCache] = None


def get_query_cache() -> QueryCache:
    global _cache
    if _cache is None:
        _cache = QueryCache()
    return _cache
