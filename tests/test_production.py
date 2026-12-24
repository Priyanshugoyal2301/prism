"""Production-scale layer: pgvector wiring, API keys, cache, sessions,
metrics/ready, audit, config validation. Fake DB/Redis only."""
import time

import pytest
from fastapi.testclient import TestClient

from app.apikeys import ApiKeyStore
from app.cache import QueryCache
from app.config import Settings
from app.observability import AuditLog, Metrics
from app.retrieval.pgvector import PgVectorDenseIndex, PgVectorStore, ingest_to_db
from app.schemas import Chunk
from app.session_backend import MemoryBackend, RedisBackend
from app.synthesis.session import Session, SessionStore


class FakeCursor:
    def __init__(self, conn): self.conn = conn
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params))
        if "prism_chunks" in sql and "GROUP BY" in sql:
            self.conn.rows = [("default", 3), ("handbook", 2)]
        elif "ts_rank" in sql:
            self.conn.rows = [("Doc_1 §1", "Doc_1", "§1", "T", "H", "body", 0.5)]
        elif "SELECT count" in sql:
            self.conn.rows = [(3,)]
        elif "<=>" in sql:
            self.conn.rows = [("Doc_1 §1", "Doc_1", "§1", "T", "H", "body", 0.91)]
    def executemany(self, sql, rows): self.conn.executed.append((sql, list(rows)))
    def fetchall(self): return self.conn.rows
    def fetchone(self): return self.conn.rows[0] if self.conn.rows else (1,)


class FakeConn:
    def __init__(self): self.executed = []; self.rows = []; self.commits = 0
    def cursor(self): return FakeCursor(self)
    def commit(self): self.commits += 1
    def close(self): pass


class FakeRedis:
    def __init__(self): self.data = {}
    def get(self, k): return self.data.get(k)
    def setex(self, k, ttl, v): self.data[k] = v
    def delete(self, k): self.data.pop(k, None)
    def scan_iter(self, match="*"):
        import fnmatch
        return [k for k in list(self.data) if fnmatch.fnmatch(k, match)]


def test_pgvector_fts_collections_ping_delete():
    conn = FakeConn()
    store = PgVectorStore("postgresql://x/db", connect=lambda url: conn)
    hits = store.query_text("cancellation policy", collection="handbook")
    assert hits and hits[0].bm25_score == 0.5
    sql, params = conn.executed[-1]
    assert "websearch_to_tsquery" in sql and params[1] == "handbook"
    assert store.list_collections()[1] == {"name": "handbook", "chunks": 2}
    assert store.ping() is True
    store.delete_collection("handbook")
    assert "DELETE" in conn.executed[-1][0]
    with pytest.raises(ValueError):
        store.upsert_chunks([Chunk(chunk_id="a", doc_id="a", section="§1", text="x")],
                            [[0.1, 0.2]])  # wrong dim rejected


def test_pgvector_dense_index_and_ingest_batch():
    conn = FakeConn()
    store = PgVectorStore("postgresql://x/db", connect=lambda url: conn)

    class FakeEmbedder:
        def embed_query(self, text): return [0.1] * 384
        def embed_texts(self, texts): return [[0.1] * 384 for _ in texts]

    dense = PgVectorDenseIndex(store, collection="handbook", embedder=FakeEmbedder())
    hits = dense.query("cancellation?")
    assert hits[0].dense_score == 0.91
    assert conn.executed[-1][1][1] == "handbook"  # collection-scoped SQL

    docs = [{"doc_id": "D1", "title": "T",
             "sections": [{"id": "§1", "heading": "H", "body": "hello world"}]}]
    assert ingest_to_db(docs, collection="handbook", store=store,
                        embedder=FakeEmbedder()) == 1


def test_api_keys_scopes_expiry_revoke(tmp_path):
    store = ApiKeyStore(str(tmp_path / "keys.json"))
    key, plaintext = store.create("acme", scopes=["query"],
                                  collections=["handbook"], ttl_days=1)
    assert plaintext.startswith("prism_")
    assert store.verify(plaintext).id == key.id
    assert store.verify(plaintext).allows("query", "handbook")
    assert not store.verify(plaintext).allows("query", "secret-docs")
    assert not store.verify(plaintext).allows("ingest", "handbook")
    assert store.verify("prism_deadbeef_wrong") is None
    # stored file never contains the plaintext secret
    assert plaintext.split("_", 2)[2] not in (tmp_path / "keys.json").read_text()
    store.revoke(key.id)
    assert store.verify(plaintext) is None
    old, old_plain = store.create("old", ttl_days=-1)
    assert store.verify(old_plain) is None  # expired


def test_query_cache_ttl_lru_redis():
    cache = QueryCache(ttl_s=60, max_entries=2)
    cache.put("a", 1); cache.put("b", 2); cache.put("c", 3)
    assert cache.get("a") is None and cache.get("c") == 3  # LRU evicted
    short = QueryCache(ttl_s=0.01, max_entries=10)
    short.put("x", 1); time.sleep(0.02)
    assert short.get("x") is None
    redis_cache = QueryCache(ttl_s=60, max_entries=10, redis_client=FakeRedis())
    redis_cache.put("k", {"v": 1})
    assert redis_cache.get("k") == {"v": 1}
    assert redis_cache.backend == "redis"


def test_session_backend_roundtrip():
    backend = RedisBackend(FakeRedis())
    store = SessionStore(backend=backend)
    session = store.get_or_create("11111111-1111-1111-1111-111111111111")
    session.append_chunk("hello workshop", 0.0)
    session.answer_version = 2
    store.persist(session.session_id)
    # Fresh store (another replica) restores from backend.
    store2 = SessionStore(backend=backend)
    restored = store2.get_or_create(session.session_id)
    assert restored.utterance_buffer == "hello workshop"
    assert restored.answer_version == 2
    store2.reset(session.session_id)
    assert backend.load(session.session_id) is None
    assert SessionStore(backend=MemoryBackend()).backend_name == "memory"


def test_metrics_prometheus_and_audit_privacy(tmp_path):
    m = Metrics()
    m.inc("prism_turns_total")
    m.observe_ms("prism_turn_latency_ms", 42)
    text = m.render_prometheus()
    assert "prism_turns_total 1" in text
    assert 'prism_turn_latency_ms_bucket{le="50"} 1' in text
    audit = AuditLog(path=str(tmp_path / "audit.jsonl"), enabled=True)
    audit.record_query(session_id="s1", collection="default",
                       query="secret question text", answer_version=1, citations=2)
    entries = audit.tail()
    assert entries and "secret question" not in str(entries)
    assert entries[0]["query_len"] == len("secret question text")


def test_config_validation():
    with pytest.raises(Exception):
        Settings(session_backend="redis", redis_url="")
    with pytest.raises(Exception):
        Settings(database_url="mysql://x")
    with pytest.raises(Exception):
        Settings(db_pool_min=5, db_pool_max=2)
    assert Settings(database_url="postgresql://x/db").storage_backend == "pgvector"


def test_ready_metrics_health_admin():
    from app.main import create_app
    with TestClient(create_app()) as client:
        health = client.get("/health").json()
        assert health["storage_backend"] in ("in-memory", "pgvector")
        assert "session_backend" in health
        ready = client.get("/ready")
        assert ready.status_code in (200, 503)
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "prism_index_chunks" in metrics.text
        assert client.get("/metrics.json").status_code == 200
        # Admin guarded in open mode without admin token configured:
        # APP_API_TOKEN empty -> admin_ok false -> 403.
        assert client.get("/admin/api-keys").status_code in (401, 403)
