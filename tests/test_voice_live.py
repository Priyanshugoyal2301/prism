"""Truly-live voice: speaking fetches documents, no send step.

Partial interim transcripts trigger incremental SSE retrieval while the
owner is still talking (his browser blocks the WebSocket), debounced and
latest-wins; only the final answer may be spoken aloud.
"""
from fastapi.testclient import TestClient
from app.main import create_app


def _page():
    with TestClient(create_app()) as client:
        return client.get("/").text


def test_voice_not_gated_on_websocket():
    page = _page()
    assert "Backend is still waking — voice starts" not in page
    assert 'voiceTransport = state.wsOpen ? "websocket" : "sse"' in page


def test_live_partial_fetch_wiring():
    page = _page()
    assert 'id="voiceLive"' in page
    assert "listening + fetching live" in page
    assert "function runVoiceFetch" in page
    assert "function scheduleVoiceFetch" in page
    assert 'runSse("/ask/stream", { question: text' in page
    # ~5 new settled words -> urgent, otherwise 800 ms debounce
    assert ">= 5" in page and "urgent ? 200 : 800" in page
    # latest-wins cancellation of stale partial streams
    assert "cancelVoiceFetch" in page and "registerCancel" in page
    assert "seq !== voiceFetchSeq" in page
    # interim results schedule fetches; final utterance fetches final answer
    assert "scheduleVoiceFetch();   /* SSE live-fetch path" in page
    assert "runVoiceFetch(full, true)" in page


def test_partial_answers_never_spoken():
    page = _page()
    assert "voiceSuppressSpeak = !isFinal" in page
    assert "if (voiceSuppressSpeak) return;" in page
