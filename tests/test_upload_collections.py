import base64
import io
import uuid
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.collections import collection_token_ok, get_registry
from app.config import get_settings
from app.ingest import ingest_bytes
from app.main import app


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_docx_and_html_ingest():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml",
                   '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                   '<w:body><w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Leave Policy</w:t></w:r></w:p>'
                   '<w:p><w:r><w:t>Annual leave is 21 days.</w:t></w:r></w:p></w:body></w:document>')
    doc = ingest_bytes("leave.docx", buf.getvalue())
    assert doc["title"] == "Leave Policy"
    assert "21 days" in doc["sections"][0]["body"] or "21 days" in doc["sections"][-1]["body"]
    doc = ingest_bytes("page.html", b"<title>Guide</title><h1>Fees</h1><p>Late fee is 50 rupees.</p><script>alert(1)</script>")
    assert doc["title"] == "Guide"
    assert "alert" not in str(doc)
    with pytest.raises(RuntimeError):
        ingest_bytes("../../evil.exe", b"MZ")
    with pytest.raises(RuntimeError):
        ingest_bytes("bad.docx", b"not a zip")


def test_upload_then_ask_session_isolated(client):
    sid, other = str(uuid.uuid4()), str(uuid.uuid4())
    r = client.post("/upload", json={"session_id": sid, "files": [
        {"name": "zorblax.md", "content_base64": b64(b"# Zorblax\n\n## Refunds\n\nThe Zorblax refund window is 47 days.\n")}]})
    assert r.status_code == 200, r.text
    assert r.json()["ephemeral"] is True
    r = client.post("/ask", json={"question": "What is the Zorblax refund window?", "session_id": sid})
    assert "47 days" in r.json()["answer"]
    assert r.json()["citations"]
    r = client.post("/ask", json={"question": "What is the Zorblax refund window?", "session_id": other})
    assert "47 days" not in r.json()["answer"]
    r = client.post("/upload/clear", json={"session_id": sid, "collection": "default"})
    assert r.json()["collection"] == "default"
    r = client.post("/ask", json={"question": "What is the Zorblax refund window?", "session_id": sid})
    assert "47 days" not in r.json()["answer"]


def test_upload_rejections(client):
    sid = str(uuid.uuid4())
    r = client.post("/upload", json={"session_id": sid, "files": [
        {"name": "x.exe", "content_base64": b64(b"MZ")}]})
    assert r.status_code == 400
    r = client.post("/upload", json={"session_id": sid, "files": [
        {"name": "x.txt", "content_base64": "!!!not-base64!!!"}]})
    assert r.status_code == 400
    r = client.post("/upload", json={"session_id": sid, "files": [
        {"name": f"f{i}.txt", "content_base64": b64(b"hello world")} for i in range(11)]})
    assert r.status_code == 400
    r = client.post("/upload", json={"session_id": "not-a-uuid", "files": [
        {"name": "x.txt", "content_base64": b64(b"hello")}]})
    assert r.status_code == 422


def test_named_collections_create_select_ask(client):
    sid = str(uuid.uuid4())
    # Anonymous visitors cannot create named (shared) collections.
    r = client.post("/collections", json={"name": "handbook-test", "files": []})
    assert r.status_code == 401, r.text
    client.post("/auth/register", json={"username": "handbook-user",
                                        "password": "correct horse 9"})
    tok = client.post("/auth/login", json={
        "identifier": "handbook-user",
        "password": "correct horse 9"}).json()["token"]
    user = {"Authorization": f"Bearer {tok}"}
    r = client.post("/collections", headers=user,
                    json={"name": "handbook-test", "files": [
        {"name": "h.txt", "content_base64": b64(b"The handbook secret code word is mango-77 for staff.")}]})
    assert r.status_code == 200, r.text
    assert any(c["name"] == "handbook-test" for c in
               client.get("/collections", headers=user).json()["collections"])
    r = client.post("/ask", headers=user,
                    json={"question": "What is the handbook secret code word?",
                          "session_id": sid, "collection": "handbook-test"})
    assert "mango-77" in r.json()["answer"]
    r = client.post("/collections/select", json={"session_id": sid, "collection": "nope-nope"})
    assert r.status_code == 400
    r = client.post("/collections", headers=user,
                    json={"name": "../evil", "files": []})
    assert r.status_code == 400


def test_collection_token_scope(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "collection_tokens", "private-docs:s3cret-scope")
    monkeypatch.setattr(cfg, "app_api_token", "admin-token")
    assert collection_token_ok("private-docs", "s3cret-scope")
    assert collection_token_ok("private-docs", "admin-token")
    assert not collection_token_ok("private-docs", "wrong")
    assert not collection_token_ok("private-docs", "")
    assert collection_token_ok("unscoped", "")
    assert collection_token_ok("default", "")
