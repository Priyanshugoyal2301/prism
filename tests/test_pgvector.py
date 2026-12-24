from app.retrieval.pgvector import PgVectorStore, SCHEMA_SQL, get_pgvector_store
from app.schemas import Chunk


class FakeCursor:
    def __init__(self, conn): self.conn = conn
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, sql, params=None): self.conn.executed.append((sql, params))
    def executemany(self, sql, rows): self.conn.executed.append((sql, list(rows)))
    def fetchall(self): return self.conn.rows
    def fetchone(self): return (len(self.conn.rows),)


class FakeConn:
    def __init__(self, rows=()): self.executed = []; self.rows = list(rows); self.commits = 0
    def cursor(self): return FakeCursor(self)
    def commit(self): self.commits += 1


def test_unset_database_url_means_in_memory(monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "database_url", "")
    assert get_pgvector_store() is None


def test_schema_and_upsert_and_query_with_fake_db():
    assert "CREATE EXTENSION IF NOT EXISTS vector" in SCHEMA_SQL
    assert "vector(384)" in SCHEMA_SQL and "hnsw" in SCHEMA_SQL.lower()
    conn = FakeConn(rows=[("Doc_1 §1", "Doc_1", "§1", "T", "H", "body text here", 0.91)])
    store = PgVectorStore("postgresql://example/db", connect=lambda url: conn)
    store.init_schema()
    chunk = Chunk(chunk_id="Doc_1 §1", doc_id="Doc_1", section="§1",
                  text="body text here", metadata={"title": "T", "heading": "H"})
    assert store.upsert_chunks([chunk], [[0.1, 0.2, 0.3]]) == 1
    hits = store.query([0.1, 0.2, 0.3], top_k=5)
    assert hits[0].chunk.chunk_id == "Doc_1 §1"
    assert hits[0].dense_score == 0.91
    assert conn.commits >= 2
    sql = " ".join(s for s, _ in conn.executed)
    assert "ON CONFLICT" in sql and "<=>" in sql
