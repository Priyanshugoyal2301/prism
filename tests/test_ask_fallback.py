"""HTTP /ask fallback + server-injected initial health.

These cover the browser failure mode where document navigation works but
same-origin fetch/WebSocket upgrades are blocked: the page must arrive with
truthful status, and one POST must return the same cited pipeline result.
"""

from __future__ import annotations

import json
import re
import uuid

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import create_app
from app.schemas import AskRequest

QUESTION = (
    "I need to plan a customer workshop in Pune for 30 people, and I need "
    "the cancellation policy and the catering options."
)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def test_ask_returns_decomposition_claims_citations_and_telemetry(client):
    response = client.post(
        "/ask",
        json={"question": QUESTION, "session_id": str(uuid.uuid4())},
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["transport"] == "http_fallback"
    assert data["question"] == QUESTION
    assert data["answer"]
    assert data["answer_version"] >= 1
    assert data["sub_queries"], "decomposition must be renderable as cards"
    assert all(sq["id"] and sq["text"] for sq in data["sub_queries"])
    assert data["claims"], "claims must be renderable on the cards"
    assert data["citations"], "fallback answer must carry citations"
    assert all(c.startswith("Doc_") for c in data["citations"])
    assert any(claim["citations"] for claim in data["claims"])
    assert data["retrieval_events"]
    assert data["telemetry_events"]
    assert data["turn_record"]["answer"] == data["answer"]
    assert data["duration_ms"] >= 0


def test_ask_answer_has_no_duplicated_claim(client):
    """Venue + cancellation sub-queries both retrieve Doc_01 §1 first;
    the answer must state that paragraph once (and ideally surface the
    next distinct hit, the cancellation policy, instead)."""
    response = client.post(
        "/ask",
        json={"question": QUESTION, "session_id": str(uuid.uuid4())},
    )
    assert response.status_code == 200, response.text
    data = response.json()

    texts = [" ".join(c["text"].lower().split()) for c in data["claims"]]
    assert len(texts) == len(set(texts)), f"duplicated claim in {texts}"
    paragraphs = [p.strip() for p in data["answer"].split("\n\n") if p.strip()]
    assert len(paragraphs) == len(set(paragraphs)), data["answer"]
    assert data["answer"].count("Customer workshops for up to 30 people") == 1
    assert "cancellation policy" in data["answer"].lower()
    assert "Doc_02 §1" in data["citations"]


def test_frontend_health_blocked_state_is_not_alarming(client):
    """Injected-health + blocked fetch must not scare the visitor:
    no 'Live link blocked' banner, no 'live link retrying' header;
    details belong in the telemetry log, banner only on Stream failure."""
    page = client.get("/").text
    assert "Live link blocked" not in page
    assert "live link retrying" not in page
    assert "Transport failed" in page  # banner reserved for real failure


def test_ask_is_retry_safe_for_same_session(client):
    session_id = str(uuid.uuid4())
    first = client.post("/ask", json={"question": QUESTION, "session_id": session_id})
    second = client.post("/ask", json={"question": QUESTION, "session_id": session_id})

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    # One-turn semantics: retry resets rather than patching as a late detail.
    assert second.json()["answer_version"] == first.json()["answer_version"] == 1
    assert second.json()["citations"]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   \n\t"},
        {"question": "x" * 2001},
        {"question": QUESTION, "session_id": "not-a-uuid"},
        {"session_id": str(uuid.uuid4())},
    ],
)
def test_ask_validation_rejects_bad_input(client, payload):
    response = client.post("/ask", json=payload)
    assert response.status_code == 422, response.text


def test_ask_request_trims_question():
    assert AskRequest(question="  hello prism  ").question == "hello prism"
    with pytest.raises(ValidationError):
        AskRequest(question="   ")


def test_homepage_injects_initial_health_and_header_readouts(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    page = response.text

    match = re.search(
        r'<script id="prism-initial-state" type="application/json">(.*?)</script>',
        page,
        flags=re.DOTALL,
    )
    assert match, "initial-state script missing"
    injected = json.loads(match.group(1))
    assert injected["status"] == "ok"
    assert injected["corpus_loaded"] is True
    assert injected["index_chunks"] > 0
    assert "rules_only_mode" in injected
    assert injected["version"]

    assert '<span id="statusText">backend online</span>' in page
    assert f'{injected["index_chunks"]:,} chunks' in page
    assert f'v{injected["version"]}' in page
    assert ('rules-only' in page) or ('>LLM<' in page)


def test_ask_late_patches_existing_answer_to_v2(client):
    session_id = str(uuid.uuid4())
    first = client.post("/ask", json={"question": QUESTION, "session_id": session_id})
    assert first.status_code == 200, first.text
    assert first.json()["answer_version"] == 1

    late = client.post(
        "/ask/late",
        json={
            "question": QUESTION,
            "late_detail": "Actually make it 45 people and vegetarian catering only.",
            "session_id": session_id,
        },
    )
    assert late.status_code == 200, late.text
    data = late.json()
    assert data["previous_answer_version"] == 1
    assert data["answer_version"] == 2
    assert data["is_refinement"] is True
    assert data["answer_diff"]["version_from"] == 1
    assert data["answer_diff"]["version_to"] == 2
    assert data["answer_diff"]["ops"]
    assert data["citations"] and all(c.startswith(("Doc_", "KB_")) for c in data["citations"])
    assert data["claims"] and data["sub_queries"]


def test_ask_late_without_prior_answer_runs_question_then_patches(client):
    """Button must not dead-end before any Stream: question + late detail
    in one call still yields a v1 -> v2 patch (international trip)."""
    response = client.post(
        "/ask/late",
        json={
            "question": "What is the reimbursement policy for my business trip?",
            "late_detail": (
                "Actually, the trip was international and the booking "
                "was made after travel."
            ),
            "session_id": str(uuid.uuid4()),
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["previous_answer_version"] == 1
    assert data["answer_version"] == 2
    assert data["answer_diff"] is not None
    assert "international" in data["answer"].lower()
    assert any(c.startswith("Doc_05") for c in data["citations"])


def test_ask_late_without_question_or_prior_answer_is_clear_400(client):
    response = client.post(
        "/ask/late",
        json={"late_detail": "actually international", "session_id": str(uuid.uuid4())},
    )
    assert response.status_code == 400, response.text
    assert "stream a question first" in response.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [
        {"late_detail": ""},
        {"late_detail": "   "},
        {"late_detail": "x" * 2001},
        {"late_detail": "ok", "session_id": "not-a-uuid"},
        {"question": QUESTION},
    ],
)
def test_ask_late_validation_rejects_bad_input(client, payload):
    response = client.post("/ask/late", json=payload)
    assert response.status_code == 422, response.text


def test_frontend_late_detail_not_gated_on_websocket(client):
    page = client.get("/").text
    assert "els.lateBtn.disabled = !state.wsOpen" not in page
    assert "els.lateInput.disabled = false" in page
    assert "/ask/late" in page
    assert "cannot send — socket is offline" not in page
