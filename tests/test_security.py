"""Security regression tests: auth enforcement, rate limits, body caps,
origin checks, headers, and input bounds."""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.security import origin_ok, rate_limiter, token_ok


@pytest.fixture()
def client():
    with TestClient(create_app()) as c:
        yield c


@pytest.fixture()
def token_mode():
    cfg = get_settings()
    old_mode, old_token = cfg.auth_mode, cfg.app_api_token
    cfg.auth_mode, cfg.app_api_token = "token", "test-secret-token"
    yield cfg
    cfg.auth_mode, cfg.app_api_token = old_mode, old_token


def test_security_headers_present(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "no-referrer"


def test_token_mode_blocks_unauthenticated_ask(client, token_mode):
    r = client.post("/ask", json={"question": "workshop in Pune?"})
    assert r.status_code == 401
    r = client.post(
        "/ask",
        json={"question": "workshop in Pune?"},
        headers={"Authorization": "Bearer test-secret-token"},
    )
    assert r.status_code == 200
    # Health and the console stay public.
    assert client.get("/health").status_code == 200


def test_token_mode_fails_closed_without_token(client, token_mode):
    token_mode.app_api_token = ""
    r = client.post("/ask", json={"question": "hi"})
    assert r.status_code == 503


def test_token_ok_constant_time_paths(token_mode):
    assert token_ok({"x-api-key": "test-secret-token"}, {})
    assert token_ok({}, {"api_key": "test-secret-token"})
    assert not token_ok({"x-api-key": "wrong"}, {})
    assert not token_ok({}, {})


def test_cross_site_origin_blocked(client):
    r = client.post(
        "/ask",
        json={"question": "workshop?"},
        headers={"Origin": "https://evil.example"},
    )
    assert r.status_code == 403
    assert origin_ok(None, "example.com")
    assert origin_ok("https://priyanshugoyal2301.github.io", "x")
    assert not origin_ok("https://evil.example", "prism.example")


def test_oversized_body_rejected(client):
    r = client.post(
        "/ask",
        content=b'{"question": "' + b"x" * 70000 + b'"}',
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 413


def test_rate_limit_returns_429(client, monkeypatch):
    cfg = get_settings()
    monkeypatch.setattr(cfg, "rate_limit_requests_per_min", 2)
    rate_limiter._hits.clear()
    codes = [
        client.post("/session/%s/reset" % uuid.uuid4()).status_code
        for _ in range(3)
    ]
    assert codes[:2] == [200, 200]
    assert codes[2] == 429
    rate_limiter._hits.clear()


def test_session_reset_requires_uuid(client):
    assert client.post("/session/not-a-uuid/reset").status_code == 400


def test_replay_bounds(client):
    r = client.post("/replay", json={"scenario_name": "../../etc/passwd"})
    assert r.status_code == 422
    big = {
        "chunks": [
            {
                "session_id": str(uuid.uuid4()),
                "chunk_id": f"c{i}",
                "text": "hello",
                "t_start_s": 0,
            }
            for i in range(201)
        ]
    }
    assert client.post("/replay", json=big).status_code == 422


def test_websocket_rejects_bad_session_and_origin(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/stream/not-a-uuid"):
            pass
    with pytest.raises(Exception):
        with client.websocket_connect(
            f"/ws/stream/{uuid.uuid4()}",
            headers={"Origin": "https://evil.example"},
        ):
            pass
