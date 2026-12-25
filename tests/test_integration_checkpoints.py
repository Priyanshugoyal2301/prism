"""End-to-end API tests for the roadmap checkpoints: accounts/ACLs,
incremental documents, export formats, sample libraries, zip ingest."""
import base64
import io
import uuid
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.accounts import reset_account_store
from app.main import app


@pytest.fixture(scope="module")
def client():
    reset_account_store()
    with TestClient(app) as c:
        yield c


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def register_login(client, username):
    r = client.post("/auth/register",
                    json={"username": username, "password": "correct horse 9"})
    assert r.status_code == 200, r.text
    r = client.post("/auth/login",
                    json={"identifier": username, "password": "correct horse 9"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_account_collection_isolation(client):
    a = register_login(client, "alice-ck")
    b = register_login(client, "bob-ck")
    sid = str(uuid.uuid4())
    doc = {"name": "secret.txt",
           "content_base64": b64(b"# Falcon Plan\n\nThe falcon launch code is mango-42.\n")}
    r = client.post("/collections", headers=a,
                    json={"name": "alice-private", "files": [doc]})
    assert r.status_code == 200, r.text

    # Owner can ask and gets the cited fact.
    r = client.post("/ask", headers=a, json={
        "question": "What is the falcon launch code?",
        "session_id": sid, "collection": "alice-private"})
    assert r.status_code == 200, r.text
    assert "mango-42" in r.json()["answer"]

    # Another signed-in user and an anonymous visitor cannot.
    for headers in (b, {}):
        r = client.post("/ask", headers=headers, json={
            "question": "What is the falcon launch code?",
            "session_id": str(uuid.uuid4()), "collection": "alice-private"})
        assert r.status_code == 403, r.text
        r = client.get("/collections/alice-private/documents", headers=headers)
        assert r.status_code == 403
    # Not listed for others either.
    names = [c["name"] for c in client.get("/collections", headers=b).json()["collections"]]
    assert "alice-private" not in names

    # Sharing grants read, not write.
    r = client.post("/collections/alice-private/share", headers=a,
                    json={"username": "bob-ck"})
    assert r.status_code == 200, r.text
    r = client.post("/ask", headers=b, json={
        "question": "What is the falcon launch code?",
        "session_id": str(uuid.uuid4()), "collection": "alice-private"})
    assert r.status_code == 200 and "mango-42" in r.json()["answer"]
    r = client.put("/collections/alice-private/documents", headers=b,
                   json={"files": [doc]})
    assert r.status_code == 403

    # Anonymous demo still works.
    r = client.post("/ask", json={"question": "What is the cancellation policy?",
                                  "session_id": str(uuid.uuid4())})
    assert r.status_code == 200


def test_incremental_documents_via_api(client):
    # Named-collection writes require sign-in (anonymous = session only).
    assert client.put("/collections/incremental-api/documents",
                      json={"documents": []}).status_code == 401
    user = register_login(client, "incremental-ck")
    name = "incremental-api"
    r = client.put(f"/collections/{name}/documents", headers=user, json={"documents": [
        {"doc_id": "Doc_alpha", "title": "Alpha",
         "sections": [{"id": "§1", "heading": "A",
                       "body": "The alpha widget weighs 3 kilograms."}]}]})
    assert r.status_code == 200, r.text
    assert r.json()["added"] == 1
    r = client.put(f"/collections/{name}/documents", headers=user, json={"documents": [
        {"doc_id": "Doc_alpha", "title": "Alpha",
         "sections": [{"id": "§1", "heading": "A",
                       "body": "The alpha widget weighs 7 kilograms."}]},
        {"doc_id": "Doc_beta", "title": "Beta",
         "sections": [{"id": "§1", "heading": "B",
                       "body": "The beta gadget is painted purple."}]}]})
    assert r.json()["updated"] == 1 and r.json()["added"] == 1
    docs = client.get(f"/collections/{name}/documents",
                      headers=user).json()["documents"]
    assert {d["id"] for d in docs} == {"Doc_alpha", "Doc_beta"}
    r = client.post("/ask", headers=user,
                    json={"question": "How much does the alpha widget weigh?",
                          "session_id": str(uuid.uuid4()),
                          "collection": name})
    assert "7 kilograms" in r.json()["answer"]
    r = client.request("DELETE", f"/collections/{name}/documents",
                       headers=user, json={"ids": ["Doc_beta"]})
    assert r.status_code == 200 and r.json()["removed"] == 1
    docs = client.get(f"/collections/{name}/documents",
                      headers=user).json()["documents"]
    assert [d["id"] for d in docs] == ["Doc_alpha"]


def test_export_markdown_and_pdf(client):
    r = client.post("/ask", json={
        "question": "What is the cancellation policy for workshops?",
        "session_id": str(uuid.uuid4())})
    answer = r.json()
    r = client.post("/export", json={"answer": answer, "format": "markdown"})
    assert r.status_code == 200
    assert "prism answer" in r.text and "Sources" in r.text
    r = client.post("/export", json={"answer": answer, "format": "pdf"})
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF") and r.content.rstrip().endswith(b"%%EOF")


def test_sample_library_switch(client):
    samples = client.get("/samples").json()["samples"]
    assert {s["id"] for s in samples} == {
        "company-handbook", "research-papers", "legal-policies"}
    sid = str(uuid.uuid4())
    r = client.post("/samples/select",
                    json={"session_id": sid, "sample_id": "legal-policies"})
    assert r.status_code == 200, r.text
    r = client.post("/ask", json={
        "question": "How many days for a full refund on an annual subscription?",
        "session_id": sid, "collection": "sample-legal-policies"})
    assert "30 days" in r.json()["answer"]
    r = client.post("/samples/select",
                    json={"session_id": sid, "sample_id": "company-handbook"})
    assert r.json()["collection"] == "default"


def test_notion_zip_upload_via_api(client):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Team Wiki a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4.md",
                   "# Team Wiki\n\nThe office wifi password rotates every 90 days.\n")
        z.writestr("Tasks.csv", "Task,Owner\nShip prism,Priyanshu\n")
    sid = str(uuid.uuid4())
    r = client.post("/upload", json={"session_id": sid, "files": [
        {"name": "notion-export.zip", "content_base64": b64(buf.getvalue())}]})
    assert r.status_code == 200, r.text
    assert r.json()["documents"] >= 2
    r = client.post("/ask", json={
        "question": "How often does the office wifi password rotate?",
        "session_id": sid})
    assert "90 days" in r.json()["answer"]


def test_metrics_counts_rules_only_turn(client):
    before = client.get("/metrics.json").json()["total_turns"]
    r = client.post("/ask", json={
        "session_id": str(uuid.uuid4()),
        "question": "How many days of earned leave carry forward?"})
    assert r.status_code == 200, r.text
    after = client.get("/metrics.json").json()
    assert after["total_turns"] == before + 1
    assert after["avg_e2e_ms"] > 0
