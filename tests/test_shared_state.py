"""Shared state: cross-replica rate limiting + ephemeral session uploads.

Fake Redis only (no real Redis in this environment): two limiter/store
instances sharing one FakeRedis stand in for two replicas. The fake
implements the exact commands app/shared_state.py uses — incr, expire,
get, setex, delete, pipeline — with a manual clock so TTL/window expiry
is deterministic.
"""
import pytest

from app.config import get_settings
from app.session_backend import MemoryBackend, RedisBackend, make_backend
from app.shared_state import (
    InMemoryRateLimiter,
    RedisRateLimiter,
    SessionUploadStore,
    get_session_upload_store,
    make_rate_limiter,
    make_session_upload_store,
    reset_session_upload_store,
)

DOCS = [
    {"doc_id": "D1", "title": "Handbook",
     "sections": [{"id": "§1", "heading": "Leave", "body": "20 days a year"}]},
    {"doc_id": "D2", "title": "Policy",
     "sections": [{"id": "§1", "heading": "Travel", "body": "book early"}]},
]


class FakeRedis:
    """In-test Redis: string values, integer counters, TTLs, pipelines."""

    def __init__(self, start: float = 1_700_000_000.0):
        self.now = start
        self.data: dict[str, tuple[str, float | None]] = {}

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def _live(self, key):
        item = self.data.get(key)
        if item is None:
            return None
        value, expires = item
        if expires is not None and expires <= self.now:
            del self.data[key]
            return None
        return value

    def ping(self):
        return True

    def get(self, key):
        return self._live(key)

    def setex(self, key, ttl, value):
        self.data[key] = (value, self.now + ttl)
        return True

    def delete(self, *keys):
        removed = 0
        for key in keys:
            if self._live(key) is not None:
                del self.data[key]
                removed += 1
        return removed

    def incr(self, key):
        current = self._live(key)
        value = int(current) + 1 if current is not None else 1
        expires = self.data[key][1] if current is not None else None
        self.data[key] = (str(value), expires)
        return value

    def expire(self, key, ttl):
        if self._live(key) is None:
            return False
        self.data[key] = (self.data[key][0], self.now + ttl)
        return True

    def ttl(self, key):
        if self._live(key) is None:
            return -2
        expires = self.data[key][1]
        return -1 if expires is None else int(expires - self.now)

    def pipeline(self):
        return _FakePipeline(self)


class _FakePipeline:
    def __init__(self, redis):
        self._redis = redis
        self._ops = []

    def incr(self, key):
        self._ops.append(lambda: self._redis.incr(key))
        return self

    def expire(self, key, ttl):
        self._ops.append(lambda: self._redis.expire(key, ttl))
        return self

    def execute(self):
        results = [op() for op in self._ops]
        self._ops = []
        return results


class BrokenRedis:
    """Every command fails, as when Redis dies mid-flight."""

    def _fail(self, *a, **k):
        raise ConnectionError("redis is down")

    get = setex = delete = incr = expire = pipeline = ping = _fail


# ── Rate limiting ────────────────────────────────────────────────────────

def test_two_redis_limiters_share_one_combined_limit():
    fake = FakeRedis()
    replica_a = RedisRateLimiter(fake, clock=lambda: fake.now)
    replica_b = RedisRateLimiter(fake, clock=lambda: fake.now)
    # Limit 3/min combined, not 3 each.
    assert replica_a.allow("1.2.3.4", 3)
    assert replica_a.allow("1.2.3.4", 3)
    assert replica_b.allow("1.2.3.4", 3)
    assert not replica_a.allow("1.2.3.4", 3)
    assert not replica_b.allow("1.2.3.4", 3)
    # A different client key has its own counter.
    assert replica_b.allow("5.6.7.8", 3)


def test_redis_limiter_window_resets_and_key_expires():
    fake = FakeRedis()
    limiter = RedisRateLimiter(fake, clock=lambda: fake.now)
    assert limiter.allow("ip", 1, window_s=60)
    assert not limiter.allow("ip", 1, window_s=60)
    (key,) = list(fake.data)
    assert key.startswith("prism:ratelimit:")
    assert fake.ttl(key) > 0  # EXPIRE landed with the INCR
    fake.advance(61)
    assert limiter.allow("ip", 1, window_s=60)  # new bucket
    assert fake.get(key) is None  # old bucket key expired away


def test_in_memory_limiters_do_not_share():
    a, b = InMemoryRateLimiter(), InMemoryRateLimiter()
    assert a.allow("ip", 1) and not a.allow("ip", 1)
    assert b.allow("ip", 1)  # per-replica: the pre-Redis behaviour


def test_in_memory_sliding_window_expires():
    now = [1000.0]
    limiter = InMemoryRateLimiter(clock=lambda: now[0])
    assert limiter.allow("ip", 2, window_s=60)
    assert limiter.allow("ip", 2, window_s=60)
    assert not limiter.allow("ip", 2, window_s=60)
    now[0] += 61
    assert limiter.allow("ip", 2, window_s=60)


def test_redis_limiter_falls_back_when_redis_errors():
    limiter = RedisRateLimiter(BrokenRedis())
    assert limiter.allow("ip", 2)
    assert limiter.allow("ip", 2)
    assert not limiter.allow("ip", 2)  # fallback still limits, never raises


def test_make_rate_limiter_factory(monkeypatch):
    assert isinstance(make_rate_limiter(redis_client=FakeRedis()),
                      RedisRateLimiter)
    assert isinstance(make_rate_limiter(redis_url=""), InMemoryRateLimiter)
    monkeypatch.setattr(get_settings(), "redis_url", "")
    assert isinstance(make_rate_limiter(), InMemoryRateLimiter)
    # REDIS_URL set but `redis` package absent/unreachable -> in-memory.
    assert isinstance(make_rate_limiter(redis_url="redis://127.0.0.1:6399/0"),
                      InMemoryRateLimiter)


# ── Session uploads ──────────────────────────────────────────────────────

def test_upload_round_trip_across_replicas():
    fake = FakeRedis()
    replica_a = SessionUploadStore(redis_client=fake)
    replica_b = SessionUploadStore(redis_client=fake)
    assert replica_a.backend == replica_b.backend == "redis"
    replica_a.save("sess-1", DOCS)
    assert replica_b.load("sess-1") == DOCS  # uploaded on A, read on B
    assert replica_b.load("sess-other") is None
    replica_b.delete("sess-1")
    assert replica_a.load("sess-1") is None
    (key,) = list(fake.data) if fake.data else [None]
    assert key is None  # delete really removed the namespaced key


def test_upload_key_namespacing_and_ttl():
    fake = FakeRedis()
    store = SessionUploadStore(redis_client=fake, ttl_s=1800)
    store.save("sess-1", DOCS)
    (key,) = list(fake.data)
    assert key == "prism:session-uploads:sess-1"
    assert 0 < fake.ttl(key) <= 1800
    fake.advance(1801)
    assert store.load("sess-1") is None  # expired with the session TTL


def test_upload_append_accumulates_across_replicas():
    fake = FakeRedis()
    a = SessionUploadStore(redis_client=fake)
    b = SessionUploadStore(redis_client=fake)
    a.save("s", DOCS[:1])
    merged = b.append("s", DOCS[1:])
    assert merged == DOCS
    assert a.load("s") == DOCS


def test_in_memory_upload_store_ttl_and_isolation():
    now = [0.0]
    store = SessionUploadStore(ttl_s=10, clock=lambda: now[0])
    other = SessionUploadStore(ttl_s=10, clock=lambda: now[0])
    assert store.backend == "memory"
    store.save("s", DOCS)
    assert store.load("s") == DOCS
    assert other.load("s") is None  # no Redis -> replica-local, as before
    now[0] += 11
    assert store.load("s") is None


def test_upload_size_guard_and_shape_validation():
    store = SessionUploadStore(max_bytes=64)
    with pytest.raises(ValueError):
        store.save("s", DOCS)  # over the byte cap: caller answers 413
    assert store.load("s") is None  # nothing half-stored
    with pytest.raises(ValueError):
        store.save("s", {"not": "a list"})
    with pytest.raises(ValueError):
        SessionUploadStore().save("s", [{"bad": object()}])


def test_upload_store_falls_back_when_redis_errors():
    broken = BrokenRedis()
    store = SessionUploadStore(redis_client=broken)
    store.save("s", DOCS)  # must not raise
    assert store.load("s") == DOCS  # served from local fallback
    # Honest limit: another replica cannot see a fallback save.
    assert SessionUploadStore(redis_client=broken).load("s") is None
    store.delete("s")
    assert store.load("s") is None


def test_make_and_get_session_upload_store(monkeypatch):
    assert make_session_upload_store(redis_client=FakeRedis()).backend == "redis"
    assert make_session_upload_store(redis_url="").backend == "memory"
    monkeypatch.setattr(get_settings(), "redis_url", "")
    reset_session_upload_store()
    try:
        assert get_session_upload_store().backend == "memory"
        assert get_session_upload_store() is get_session_upload_store()
    finally:
        reset_session_upload_store()


# ── Security wiring ──────────────────────────────────────────────────────

def test_security_limiter_no_redis_is_in_memory(monkeypatch):
    from app import security

    monkeypatch.setattr(get_settings(), "redis_url", "")
    security.reset_rate_limiter()
    limiter = security.get_rate_limiter()
    assert isinstance(limiter, InMemoryRateLimiter)
    # The module-level proxy existing importers use delegates to it,
    # including the _hits dict tests clear.
    assert security.rate_limiter.name == "memory"
    security.rate_limiter._hits.clear()
    assert security.rate_limiter.allow("ip", 1)
    assert not security.rate_limiter.allow("ip", 1)
    security.reset_rate_limiter()


def test_security_limiter_uses_factory_when_redis_configured(monkeypatch):
    from app import security

    fake = FakeRedis()
    shared = RedisRateLimiter(fake, clock=lambda: fake.now)
    monkeypatch.setattr(get_settings(), "redis_url", "redis://example:6379/0")
    monkeypatch.setattr(security, "make_rate_limiter",
                        lambda redis_url=None: shared)
    security.reset_rate_limiter()
    try:
        assert security.get_rate_limiter() is shared
        assert security.get_rate_limiter() is shared  # cached per URL
        assert security.rate_limiter.name == "redis"
        assert security._rate_limit_ok("ip", 1)
        assert not security._rate_limit_ok("ip", 1)
    finally:
        security.reset_rate_limiter()


def test_rate_limit_ok_fails_open(monkeypatch):
    from app import security

    class Exploding:
        name = "boom"

        def allow(self, *a, **k):
            raise RuntimeError("limiter bug")

    monkeypatch.setattr(security, "get_rate_limiter", lambda: Exploding())
    assert security._rate_limit_ok("ip", 1) is True


def test_session_backend_factory_unchanged(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "session_backend", "memory")
    assert isinstance(make_backend(), MemoryBackend)
    monkeypatch.setattr(cfg, "session_backend", "auto")
    monkeypatch.setattr(cfg, "redis_url", "redis://example:6379/0")
    assert isinstance(make_backend(redis_client=FakeRedis()), RedisBackend)
