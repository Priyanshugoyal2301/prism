"""Round-2 adversarial regressions.

Headline attack: Alice asks on her private collection with session S;
an anonymous caller reuses S on POST /ask/late with
collection="default" and receives her secret from the session's prior
claims/evidence. Sessions are now bound to (identity, collection);
any change clears inherited state before patching.
"""
from __future__ import annotations

import base64
import io
import uuid
import zipfile

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.config import get_settings
from app.main import create_app
from app.security import rate_limiter

SECRET = "zebra-9911"
QUESTION = "What is the vault code?"


@pytest.fixture()
def client():
    rate_limiter._hits.clear()
    with TestClient(create_app()) as c:
        yield c
    rate_limiter._hits.clear()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def register_login(client, username):
    client.post("/auth/register",
                json={"username": username, "password": "correct horse 9"})
    r = client.post("/auth/login",
                    json={"identifier": username,
                          "password": "correct horse 9"})
    assert r.status_code == 200, r.text
    return ({"Authorization": f"Bearer {r.json()['token']}"},
            r.json()["token"])


@pytest.fixture()
def alice(client):
    """Alice with a private collection; returns (headers, token, name)."""
    headers, token = register_login(client, "alice-r2")
    name = "alice-r2-private"
    doc = {"name": "vault.txt",
           "content_base64": b64(
               f"# Vault\n\nThe vault code is {SECRET}.\n".encode())}
    r = client.post("/collections", headers=headers,
                    json={"name": name, "files": [doc]})
    assert r.status_code in (200, 409), r.text
    return headers, token, name


def alice_asks(client, headers, name, sid):
    r = client.post("/ask", headers=headers, json={
        "question": QUESTION, "session_id": sid, "collection": name})
    assert r.status_code == 200, r.text
    assert SECRET in r.text
    return r


# ── Session binding ────────────────────────────────────────────────────────

def test_anon_reusing_session_on_late_default_gets_no_secret(client, alice):
    headers, _token, name = alice
    sid = str(uuid.uuid4())
    alice_asks(client, headers, name, sid)

    # The confirmed attack: anonymous, same session, collection=default.
    r = client.post("/ask/late", json={
        "late_detail": "only the code please", "session_id": sid,
        "collection": "default"})
    assert SECRET not in r.text
    assert r.status_code == 400  # prior answer cleared; nothing to patch

    # SSE late variant, same attack.
    alice_asks(client, headers, name, sid)
    r = client.post("/ask/late/stream", json={
        "late_detail": "only the code please", "session_id": sid,
        "collection": "default"})
    assert SECRET not in r.text

    # With a question attached it answers fresh from default only.
    alice_asks(client, headers, name, sid)
    r = client.post("/ask/late", json={
        "late_detail": "only the code please", "session_id": sid,
        "collection": "default",
        "question": "What is the workshop cancellation policy?"})
    assert SECRET not in r.text


def test_other_user_and_collection_change_clear_session(client, alice):
    headers, _token, name = alice
    other, _ = register_login(client, "bob-r2")
    sid = str(uuid.uuid4())
    alice_asks(client, headers, name, sid)
    r = client.post("/ask/late", headers=other, json={
        "late_detail": "only the code please", "session_id": sid,
        "collection": "default"})
    assert SECRET not in r.text and r.status_code == 400

    # Same user, different collection: prior claims must not carry over.
    alice_asks(client, headers, name, sid)
    r = client.post("/ask/late", headers=headers, json={
        "late_detail": "only the code please", "session_id": sid,
        "collection": "default"})
    assert SECRET not in r.text and r.status_code == 400

    # Same user, same collection: late patch still works.
    alice_asks(client, headers, name, sid)
    r = client.post("/ask/late", headers=headers, json={
        "late_detail": "only the code please", "session_id": sid,
        "collection": name})
    assert r.status_code == 200 and SECRET in r.text


def test_logout_and_share_revocation_clear_session(client, alice):
    headers, token, name = alice
    bob, _ = register_login(client, "carol-r2")
    client.post(f"/collections/{name}/share", headers=headers,
                json={"username": "carol-r2"})
    sid = str(uuid.uuid4())
    r = client.post("/ask", headers=bob, json={
        "question": QUESTION, "session_id": sid, "collection": name})
    assert SECRET in r.text
    # Revoke, then Bob tries to patch the answer he already has.
    client.post(f"/collections/{name}/share", headers=headers,
                json={"username": "carol-r2", "revoke": True})
    r = client.post("/ask/late", headers=bob, json={
        "late_detail": "only the code please", "session_id": sid,
        "collection": "default"})
    assert SECRET not in r.text

    # Logout: Alice's own session state is dropped; anon reuse is clean.
    sid2 = str(uuid.uuid4())
    alice_asks(client, headers, name, sid2)
    client.post("/auth/logout", headers=headers)
    r = client.post("/ask/late", json={
        "late_detail": "only the code please", "session_id": sid2,
        "collection": "default"})
    assert SECRET not in r.text
    # Her old token no longer authenticates anywhere.
    r = client.post("/ask", headers=headers, json={
        "question": QUESTION, "session_id": str(uuid.uuid4()),
        "collection": name})
    assert r.status_code == 403 and SECRET not in r.text


def test_ws_stranger_reset_and_utterance_end(client, alice):
    headers, token, name = alice
    sid = str(uuid.uuid4())
    alice_asks(client, headers, name, sid)
    # Anonymous socket: session selection points at Alice's private
    # collection, so connect itself is refused.
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/stream/{sid}") as ws:
            ws.receive_json()
    # Owner socket works; after logout mid-socket, next chunk is refused
    # (per-message re-validation, not connect-time caching).
    with client.websocket_connect(f"/ws/stream/{sid}?api_key={token}") as ws:
        ws.send_json({"type": "reset"})
        assert ws.receive_json()["type"] == "reset_ack"
        client.post("/auth/logout", headers=headers)
        ws.send_json({"type": "chunk", "text": QUESTION,
                      "t_start_s": 0.0, "is_final": True})
        msg = ws.receive_json()
        assert SECRET not in str(msg)
        assert msg["type"] == "error"


def test_session_reset_route_refuses_stranger(client, alice):
    headers, _token, name = alice
    sid = str(uuid.uuid4())
    alice_asks(client, headers, name, sid)
    assert client.post(f"/session/{sid}/reset").status_code == 403
    assert client.post(f"/session/{sid}/reset",
                       headers=headers).status_code == 200


# ── Anonymous named collections ────────────────────────────────────────────

def test_anonymous_named_collection_writes_refused(client):
    doc = {"name": "x.txt", "content_base64": b64(b"hello world")}
    assert client.post("/collections", json={
        "name": "anon-r2", "files": [doc]}).status_code == 401
    assert client.post("/upload", json={
        "session_id": str(uuid.uuid4()), "collection": "anon-r2",
        "files": [doc]}).status_code == 401
    assert client.put("/collections/anon-r2/documents", json={
        "documents": [{"doc_id": "D", "title": "T", "sections": [
            {"id": "§1", "heading": "H", "body": "poison"}]}]}
    ).status_code == 401
    assert client.request("DELETE", "/collections/anon-r2/documents",
                          json={"ids": ["D"]}).status_code == 401
    # Session uploads and sample select stay anonymous.
    sid = str(uuid.uuid4())
    r = client.post("/upload", json={"session_id": sid, "files": [doc]})
    assert r.status_code == 200, r.text
    r = client.post("/samples/select", json={
        "session_id": sid, "sample_id": "legal-policies"})
    assert r.status_code == 200, r.text


# ── Body cap / export bounds ───────────────────────────────────────────────

def test_chunked_body_counted_not_just_content_length(client):
    cfg = get_settings()
    big = b'{"question": "' + b"x" * (cfg.max_request_bytes + 1000) + b'"}'

    def gen():
        for i in range(0, len(big), 8192):
            yield big[i:i + 8192]

    r = client.post("/ask", content=gen(),
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 413, r.text[:200]


def test_export_typed_and_bounded(client):
    ok = client.post("/export", json={
        "answer": {"answer": "hi", "claims": []}, "format": "markdown"})
    assert ok.status_code == 200
    assert client.post("/export", json={
        "answer": {"answer": "hi",
                   "claims": [{"text": "x"}] * 201}}).status_code == 422
    # Body cap (413) fires before schema validation (422) here.
    assert client.post("/export", json={
        "answer": {"answer": "x" * 100_001}}).status_code in (413, 422)
    assert client.post("/export", json={
        "answer": {"answer": "hi"}, "format": "exe"}).status_code == 422
    assert client.post("/export", json={
        "answer": "not-a-dict"}).status_code == 422


# ── Parser hardening ───────────────────────────────────────────────────────

def _docx(xml: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def test_docx_xml_cap_and_broken_inputs_are_clean_400s(client):
    from app.ingest import MAX_DOCX_XML_BYTES, ingest_bytes, read_docx
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    para = "<w:p><w:r><w:t>word </w:t></w:r></w:p>"
    big_xml = (f"<w:document {ns}><w:body>" + para * 400_000
               + "</w:body></w:document>").encode()
    assert len(big_xml) > MAX_DOCX_XML_BYTES
    with pytest.raises(RuntimeError):
        read_docx(_docx(big_xml))
    with pytest.raises(RuntimeError):
        ingest_bytes("bad.docx", _docx(b"<w:document><unclosed>"))
    with pytest.raises(RuntimeError):
        ingest_bytes("bad.pdf", b"%PDF-1.4 not really a pdf")
    # Via the API these are clean 400s, never 500s.
    for name, data in [("bad.docx", _docx(b"<broken>")),
                       ("bad.pdf", b"%PDF- garbage"),
                       ("big.csv", b"a,b\n" + b"x" * 100_000 + b",y\n")]:
        r = client.post("/upload", json={
            "session_id": str(uuid.uuid4()),
            "files": [{"name": name, "content_base64": b64(data)}]})
        assert r.status_code == 400, (name, r.status_code, r.text[:200])


def test_zip_expansion_caps_lowered_and_enforced(monkeypatch):
    from app import ingest_formats
    assert ingest_formats.MAX_ZIP_TOTAL_BYTES <= 16 * 1024 * 1024
    assert ingest_formats.MAX_ZIP_FILE_BYTES <= 4 * 1024 * 1024
    monkeypatch.setattr(ingest_formats, "MAX_ZIP_TOTAL_BYTES", 1024)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.txt", "hello " * 500)
    with pytest.raises(ValueError):
        ingest_formats.ingest_generic_zip(buf.getvalue())


def test_collection_chunk_cap(monkeypatch):
    from app.collections import CollectionRegistry
    monkeypatch.setattr(get_settings(), "collection_max_chunks", 2)
    reg = CollectionRegistry()
    docs = [{"doc_id": f"Doc_{i}", "title": f"T{i}", "sections": [
        {"id": "§1", "heading": "H", "body": " ".join(["word"] * 50)}]}
        for i in range(5)]
    with pytest.raises(ValueError):
        reg.create("capped-r2", docs)


# ── pgvector delete-stale ──────────────────────────────────────────────────

def test_pgvector_reingest_deletes_stale_rows():
    from app.retrieval.pgvector import PgVectorStore, ingest_to_db

    class FakeCursor:
        def __init__(self, conn): self.conn = conn
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None):
            self.conn.executed.append((sql, params))
        def executemany(self, sql, rows):
            self.conn.executed.append((sql, list(rows)))
        def fetchone(self): return (0,)

    class FakeConn:
        def __init__(self): self.executed = []
        def cursor(self): return FakeCursor(self)
        def commit(self): pass

    conn = FakeConn()
    store = PgVectorStore("postgresql://example/db",
                          connect=lambda url: conn)

    class FakeEmbedder:
        def embed_texts(self, texts): return [[0.1] * 384 for _ in texts]

    docs = [{"doc_id": "Doc_a", "title": "A", "sections": [
        {"id": "§1", "heading": "H", "body": "alpha body text here"}]}]
    ingest_to_db(docs, collection="c1", store=store,
                 embedder=FakeEmbedder())
    deletes = [(s, p) for s, p in conn.executed if s.startswith("DELETE")]
    assert deletes and "chunk_id <> ALL" in deletes[-1][0]
    assert deletes[-1][1][0] == "c1"
    assert deletes[-1][1][1]  # keep-list carries the fresh chunk ids


# ── Frontend token storage + CSP ───────────────────────────────────────────

def test_frontend_token_session_storage_and_csp_hashes(client):
    page = client.get("/")
    assert page.status_code == 200
    assert 'sessionStorage.getItem("prismToken")' in page.text
    assert 'localStorage.setItem("prismToken"' not in page.text
    # Signed-in token still rides WS/EventSource (headers impossible).
    assert "api_key=" in page.text and "params.api_key" in page.text
    csp = page.headers["content-security-policy"]
    script_src = [p for p in csp.split(";")
                  if p.strip().startswith("script-src")][0]
    assert "unsafe-inline" not in script_src
    assert "sha256-" in script_src
