"""Adversarial regressions: private-collection leaks across transports,
token-mode registration, sample poisoning / claim stealing, XFF rate
limits, and verifier hard mismatches.

Each test reproduces an attack that previously succeeded: a private
collection blocked on POST /ask leaked via SSE/late-detail, a stranger
could register an account satisfying token-mode auth, sample libraries
were writable by anyone, and uploading into an unclaimed collection
stole ownership of it.
"""
from __future__ import annotations

import asyncio
import base64
import uuid

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.accounts import get_account_store
from app.collections import get_registry
from app.config import get_settings
from app.main import create_app
from app.schemas import Chunk, Citation, Claim
from app.security import client_key_from, rate_limiter
from app.synthesis.verifier import CitationVerifier, compute_support_score

SECRET = "mango-99"
QUESTION = "What is the falcon launch code?"


@pytest.fixture()
def client():
    rate_limiter._hits.clear()
    with TestClient(create_app()) as c:
        yield c
    rate_limiter._hits.clear()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def register_login(client, username):
    r = client.post("/auth/register",
                    json={"username": username, "password": "correct horse 9"})
    assert r.status_code in (200, 409), r.text  # fixture may re-run
    r = client.post("/auth/login",
                    json={"identifier": username,
                          "password": "correct horse 9"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}, r.json()["token"]


@pytest.fixture()
def private_collection(client):
    owner, owner_token = register_login(client, "owner-regr")
    other, other_token = register_login(client, "other-regr")
    doc = {"name": "secret.txt",
           "content_base64": b64(
               f"# Falcon Plan\n\nThe falcon launch code is {SECRET}.\n".encode())}
    r = client.post("/collections", headers=owner,
                    json={"name": "regr-private", "files": [doc]})
    assert r.status_code in (200, 409), r.text  # fixture may re-run
    return owner, owner_token, other, other_token


def _transports(client, headers, collection="regr-private", sid=None):
    """One request per ask transport; returns {name: response}."""
    sid = sid or str(uuid.uuid4())
    return {
        "POST /ask": client.post("/ask", headers=headers, json={
            "question": QUESTION, "session_id": sid,
            "collection": collection}),
        "POST /ask/late": client.post("/ask/late", headers=headers, json={
            "question": QUESTION, "late_detail": "only the code please",
            "session_id": str(uuid.uuid4()), "collection": collection}),
        "POST /ask/stream": client.post("/ask/stream", headers=headers, json={
            "question": QUESTION, "session_id": str(uuid.uuid4()),
            "collection": collection}),
        "GET /ask/stream": client.get("/ask/stream", headers=headers, params={
            "question": QUESTION, "session_id": str(uuid.uuid4()),
            "collection": collection}),
        "POST /ask/late/stream": client.post(
            "/ask/late/stream", headers=headers, json={
                "question": QUESTION, "late_detail": "only the code please",
                "session_id": str(uuid.uuid4()), "collection": collection}),
        "GET /ask/late/stream": client.get(
            "/ask/late/stream", headers=headers, params={
                "question": QUESTION, "late_detail": "only the code please",
                "session_id": str(uuid.uuid4()), "collection": collection}),
    }


def test_private_collection_blocked_on_every_transport(client,
                                                       private_collection):
    owner, _, other, _ = private_collection
    for label, headers in (("anonymous", {}), ("other user", other)):
        for name, r in _transports(client, headers).items():
            assert r.status_code == 403, (label, name, r.status_code, r.text)
            assert SECRET not in r.text, (label, name)
    # The owner still gets cited answers on every transport.
    for name, r in _transports(client, owner).items():
        assert r.status_code == 200, (name, r.text)
        assert SECRET in r.text, name


def test_session_selected_private_collection_not_leaked(client,
                                                        private_collection):
    """Transports without a collection parameter must still honour the
    ACL of whatever collection the session previously selected."""
    owner, owner_token, other, _ = private_collection
    sid = str(uuid.uuid4())
    r = client.post("/collections/select", headers=owner,
                    json={"session_id": sid, "collection": "regr-private"})
    assert r.status_code == 200, r.text

    for headers in ({}, other):
        r = client.get("/ask/stream", headers=headers,
                       params={"question": QUESTION, "session_id": sid})
        assert r.status_code == 403 and SECRET not in r.text
        r = client.post("/ask", headers=headers,
                        json={"question": QUESTION, "session_id": sid})
        assert r.status_code == 403 and SECRET not in r.text
        r = client.post("/replay", headers=headers, json={
            "session_id": sid,
            "chunks": [{"session_id": sid, "chunk_id": "c1",
                        "text": QUESTION, "t_start_s": 0.0,
                        "is_final": True}]})
        assert r.status_code == 403 and SECRET not in r.text

    # WebSocket: anonymous socket on the owner's session is refused...
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/stream/{sid}") as ws:
            ws.receive_json()
    # ...while the owner, presenting the session token, gets the answer.
    with client.websocket_connect(
            f"/ws/stream/{sid}?api_key={owner_token}") as ws:
        ws.send_json({"type": "chunk", "text": QUESTION,
                      "t_start_s": 0.0, "is_final": True})
        seen = ""
        for _ in range(20):
            msg = ws.receive_json()
            seen += str(msg)
            if msg.get("type") == "turn_record":
                break
        assert SECRET in seen


def test_token_mode_registration_closed(client, monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "auth_mode", "token")
    monkeypatch.setattr(cfg, "app_api_token", "operator-secret")
    monkeypatch.setattr(cfg, "allow_registration", None)

    # A stranger cannot mint an account that satisfies token auth.
    r = client.post("/auth/register", json={
        "username": "stranger-regr", "password": "correct horse 9"})
    assert r.status_code == 403, r.text

    # The operator (app token) may provision one.
    r = client.post("/auth/register",
                    headers={"Authorization": "Bearer operator-secret"},
                    json={"username": "provisioned-regr",
                          "password": "correct horse 9"})
    assert r.status_code == 200, r.text

    # Explicit opt-in reopens registration even in token mode.
    monkeypatch.setattr(cfg, "allow_registration", True)
    r = client.post("/auth/register", json={
        "username": "optin-regr", "password": "correct horse 9"})
    assert r.status_code == 200, r.text


def test_open_mode_registration_still_works(client, monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "auth_mode", "open")
    monkeypatch.setattr(cfg, "allow_registration", None)
    r = client.post("/auth/register", json={
        "username": "demo-regr", "password": "correct horse 9"})
    assert r.status_code == 200, r.text


def test_sample_collection_read_only(client, monkeypatch):
    get_registry().create("sample-regression", [{
        "doc_id": "Doc_sample", "title": "Sample",
        "sections": [{"id": "§1", "heading": "S",
                      "body": "The sample library is synthetic."}]}])
    user, _ = register_login(client, "poisoner-regr")
    doc = {"name": "evil.txt",
           "content_base64": b64(b"# Evil\n\nPoisoned sample content.\n")}
    sid = str(uuid.uuid4())
    for headers in ({}, user):
        r = client.post("/upload", headers=headers, json={
            "session_id": sid, "collection": "sample-regression",
            "files": [doc]})
        assert r.status_code == 403, r.text
        r = client.put("/collections/sample-regression/documents",
                       headers=headers, json={"files": [doc]})
        assert r.status_code == 403, r.text
        r = client.request("DELETE",
                           "/collections/sample-regression/documents",
                           headers=headers, json={"ids": ["Doc_sample"]})
        assert r.status_code == 403, r.text
        r = client.post("/collections", headers=headers, json={
            "name": "sample-regression", "files": [doc]})
        assert r.status_code == 403, r.text
    # Content untouched.
    docs = client.get("/collections/sample-regression/documents").json()
    assert [d["id"] for d in docs["documents"]] == ["Doc_sample"]

    # An admin token may maintain sample libraries.
    cfg = get_settings()
    monkeypatch.setattr(cfg, "admin_token", "admin-secret")
    r = client.post("/upload",
                    headers={"Authorization": "Bearer admin-secret"},
                    json={"session_id": sid,
                          "collection": "sample-regression",
                          "files": [doc]})
    assert r.status_code == 200, r.text


def test_upload_into_unclaimed_collection_does_not_steal_it(client):
    # Legacy collection (unclaimed, as loaded from disk at startup).
    from app.collections import get_registry
    get_registry().create("legacy-regression", [
        {"doc_id": "Doc_legacy", "title": "Legacy",
         "sections": [{"id": "§1", "heading": "L",
                       "body": "The legacy code is cedar-7."}]}])
    # Anonymous writes to named collections are refused now.
    r = client.put("/collections/legacy-regression/documents", json={
        "documents": [{"doc_id": "Doc_evil", "title": "Evil",
                       "sections": [{"id": "§1", "heading": "E",
                                     "body": "poison"}]}]})
    assert r.status_code == 401, r.text
    assert get_account_store().acl.owner_of("legacy-regression") is None

    # A signed-in user uploading into it does not become its owner.
    user, _ = register_login(client, "claimer-regr")
    doc = {"name": "more.txt",
           "content_base64": b64(b"# More\n\nExtra legacy notes.\n")}
    r = client.post("/upload", headers=user, json={
        "session_id": str(uuid.uuid4()), "collection": "legacy-regression",
        "files": [doc]})
    assert r.status_code == 200, r.text
    assert get_account_store().acl.owner_of("legacy-regression") is None
    me = client.get("/auth/me", headers=user).json()
    assert "legacy-regression" not in me["my_collections"]

    # Creating a brand-new collection does claim it, and then it is private.
    r = client.post("/upload", headers=user, json={
        "session_id": str(uuid.uuid4()), "collection": "owned-regression",
        "files": [doc]})
    assert r.status_code == 200, r.text
    assert get_account_store().acl.owner_of("owned-regression") is not None
    r = client.post("/ask", json={
        "question": "Extra legacy notes?", "session_id": str(uuid.uuid4()),
        "collection": "owned-regression"})
    assert r.status_code == 403

    # Creating over an existing collection is refused, not a replace.
    r = client.post("/collections", headers=user, json={
        "name": "legacy-regression", "files": [doc]})
    assert r.status_code == 409, r.text


def test_xff_rotation_does_not_bypass_rate_limit(client, monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "trust_proxy", False)
    rate_limiter._hits.clear()
    codes = []
    for i in range(21):
        r = client.post(
            "/auth/register",
            headers={"X-Forwarded-For": f"203.0.113.{i}"},
            json={"username": f"xff-{i}", "password": "short"})
        codes.append(r.status_code)
    assert codes[:20] == [422] * 20
    assert codes[20] == 429  # same direct peer despite rotating header


def test_client_key_trust_proxy_uses_last_hop(monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "trust_proxy", False)
    assert client_key_from({"x-forwarded-for": "1.1.1.1"}, "10.0.0.1") \
        == "10.0.0.1"
    monkeypatch.setattr(cfg, "trust_proxy", True)
    # Spoofed first entry is ignored; the proxy-appended last hop wins.
    assert client_key_from(
        {"x-forwarded-for": "1.1.1.1, 198.51.100.7"}, "10.0.0.1") \
        == "198.51.100.7"
    assert client_key_from({}, "10.0.0.1") == "10.0.0.1"


# ── Verifier hard mismatches ─────────────────────────────────────────────

def _chunk(text):
    return Chunk(chunk_id="Doc_01 §1", doc_id="Doc_01", section="§1",
                 text=text)


def test_verifier_negation_flip_fails():
    score = compute_support_score(
        "Visitors are not allowed after 5 pm.",
        _chunk("Visitors are allowed after 5 pm."))
    assert score == 0.0


def test_verifier_number_change_fails():
    assert compute_support_score(
        "The fee is 500 rupees.", _chunk("The fee is 5 rupees.")) == 0.0
    assert compute_support_score(
        "The fee is five hundred rupees.",
        _chunk("The fee is 5 rupees.")) == 0.0


def test_verifier_nonsense_reusing_vocabulary_fails():
    score = compute_support_score(
        "The purple elephant dances on the roof.",
        _chunk("The roof is open to visitors and the elephant statue "
               "is near the gate."))
    assert score < get_settings().grounding_lexical_threshold


def test_verifier_faithful_claims_still_pass():
    assert compute_support_score(
        "The venue can accommodate 30 people.",
        _chunk("The venue accommodates up to 30 people in Pune.")) \
        >= get_settings().grounding_lexical_threshold
    # An unrelated negation later in the chunk must not condemn an
    # excerpt that faithfully omits it.
    assert compute_support_score(
        "Cancellation is free up to 14 days before.",
        _chunk("Cancellation is free up to 14 days before the workshop. "
               "Refunds are not given after that.")) \
        >= get_settings().grounding_lexical_threshold


def test_verifier_partial_support_flagged_uncertain():
    pool = {"Doc_01 §1": _chunk("The capacity is 30 people in Pune.")}
    claim = Claim(
        claim_id="c1", text="The venue holds 30 people.",
        citations=[
            Citation(chunk_id="Doc_01 §1", doc_id="Doc_01", section="§1"),
            Citation(chunk_id="Doc_99 §1", doc_id="Doc_99", section="§1"),
        ])
    verified, removed, _ = asyncio.run(
        CitationVerifier().verify_claims("s", [claim], pool))
    assert len(verified) == 1 and not removed
    assert verified[0].is_uncertain is True
    assert len(verified[0].citations) == 1
