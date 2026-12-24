"""SSE streaming transport: WS -> SSE (EventSource) -> POST /ask order.

Owner browser blocks fetch/WebSocket (1006) while navigation works; SSE is
plain HTTP GET via EventSource, a different browser API, and must stream
pipeline events progressively with explicit UTF-8.
"""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

QUESTION = (
    "I need to plan a customer workshop in Pune for 30 people, and I need "
    "the cancellation policy and the catering options."
)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def _events(body: str):
    events = []
    for frame in body.strip().split("\n\n"):
        name, data = None, None
        for line in frame.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if name:
            events.append((name, data))
    return events


def test_sse_ask_streams_events_progressively(client):
    with client.stream(
        "GET", "/ask/stream",
        params={"question": QUESTION, "session_id": str(uuid.uuid4())},
    ) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert "charset=utf-8" in response.headers["content-type"]
        assert response.headers.get("x-accel-buffering") == "no"
        body = "".join(response.iter_text())

    events = _events(body)
    names = [n for n, _ in events]
    assert names[0] == "transport"
    assert "controller_decision" in names
    assert "decomposition" in names
    assert "answer_complete" in names
    assert names[-1] == "ask_complete"
    # progressive order: decomposition before the completed answer
    assert names.index("decomposition") < names.index("answer_complete")
    final = events[-1][1]
    assert final["transport"] == "sse"
    assert final["citations"]
    assert final["claims"]


def test_sse_ask_post_variant(client):
    response = client.post(
        "/ask/stream",
        json={"question": QUESTION, "session_id": str(uuid.uuid4())},
    )
    assert response.status_code == 200
    names = [n for n, _ in _events(response.text)]
    assert names[-1] == "ask_complete"


def test_sse_late_streams_patch(client):
    session_id = str(uuid.uuid4())
    ask = client.post("/ask", json={"question": QUESTION, "session_id": session_id})
    assert ask.status_code == 200
    with client.stream(
        "GET", "/ask/late/stream",
        params={
            "late_detail": "Actually make it 45 people and vegetarian catering only",
            "question": QUESTION,
            "session_id": session_id,
        },
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())
    events = _events(body)
    names = [n for n, _ in events]
    assert names[-1] == "ask_complete"
    final = events[-1][1]
    assert final["transport"] == "sse"
    assert final["is_refinement"] or final["answer_version"] >= 2


def test_sse_validation_error_is_400(client):
    response = client.get("/ask/stream", params={"question": "  "})
    assert response.status_code == 400


def test_frontend_transport_order_and_diagnostics(client):
    page = client.get("/").text
    assert 'id="transportDiag"' in page
    assert "WebSocket → SSE stream → HTTP fallback" in page
    assert "new EventSource" in page
    assert 'runSseAsk(text, "WebSocket did not open within 3s")' in page
    assert "runSseLate" in page
    assert "setTransportDiag" in page
    # readable citations, no raw KB ids / section symbol in visible labels
    assert "prettyDocId" in page
    assert '"Section " +' in page
    assert "charset" in page.lower()
