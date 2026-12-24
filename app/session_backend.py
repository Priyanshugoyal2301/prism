"""session_backend.py — pluggable session persistence for horizontal scaling.

Default: in-memory (single instance, demo). With REDIS_URL set and the
optional `redis` package installed, session state (answer versions,
claim graph, evidence pool) is JSON in Redis with TTL, so any replica
can serve the next chunk of a session — WebSocket stickiness becomes a
latency optimisation, not a correctness requirement. The in-process
Session object remains the working copy; the store loads on first touch
and persists after each completed turn (see SessionStore.persist).
"""
from __future__ import annotations

import json
from typing import Optional, Protocol

from app.config import get_settings
from app.observability import log_event


class SessionBackend(Protocol):
    name: str

    def load(self, session_id: str) -> Optional[dict]: ...
    def save(self, session_id: str, state: dict, ttl_s: float) -> None: ...
    def delete(self, session_id: str) -> None: ...


class MemoryBackend:
    name = "memory"

    def __init__(self) -> None:
        self._data: dict[str, dict] = {}

    def load(self, session_id: str) -> Optional[dict]:
        return self._data.get(session_id)

    def save(self, session_id: str, state: dict, ttl_s: float) -> None:
        self._data[session_id] = state

    def delete(self, session_id: str) -> None:
        self._data.pop(session_id, None)


class RedisBackend:
    name = "redis"

    def __init__(self, client) -> None:
        self._redis = client

    @staticmethod
    def _key(session_id: str) -> str:
        return f"prism:session:{session_id}"

    def load(self, session_id: str) -> Optional[dict]:
        try:
            raw = self._redis.get(self._key(session_id))
            return json.loads(raw) if raw else None
        except Exception as e:
            log_event("session_redis_error", f"load failed: {e}")
            return None

    def save(self, session_id: str, state: dict, ttl_s: float) -> None:
        try:
            self._redis.setex(self._key(session_id), max(60, int(ttl_s)),
                              json.dumps(state, default=str))
        except Exception as e:
            log_event("session_redis_error", f"save failed: {e}")

    def delete(self, session_id: str) -> None:
        try:
            self._redis.delete(self._key(session_id))
        except Exception:
            pass


def make_backend(redis_client=None) -> SessionBackend:
    cfg = get_settings()
    want_redis = cfg.session_backend == "redis" or (
        cfg.session_backend == "auto" and bool(cfg.redis_url.strip()))
    if not want_redis:
        return MemoryBackend()
    if redis_client is not None:
        return RedisBackend(redis_client)
    try:
        import redis
    except ImportError:
        log_event("session_redis_unavailable",
                  "REDIS_URL set but `redis` package missing; in-memory sessions")
        return MemoryBackend()
    try:
        client = redis.Redis.from_url(cfg.redis_url.strip(),
                                      socket_connect_timeout=2, socket_timeout=2,
                                      decode_responses=True)
        client.ping()
        return RedisBackend(client)
    except Exception as e:
        log_event("session_redis_unavailable",
                  f"redis unreachable ({e}); in-memory sessions")
        return MemoryBackend()
