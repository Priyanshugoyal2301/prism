"""Frontend regressions found by real use (2026-12-25).

The owner tested voice successfully but found nothing for drag-and-drop:
the dropzone existed live, buried a screen below the Speak controls.
These checks keep upload discoverable and keep the metrics panel reading
the JSON endpoint (/metrics is Prometheus text, not JSON).
"""
from pathlib import Path

HTML = (Path(__file__).parent.parent / "frontend" / "index.html").read_text()


def test_upload_button_next_to_speak():
    assert 'id="uploadBtn"' in HTML
    assert HTML.index('id="micBtn"') < HTML.index('id="uploadBtn"') < HTML.index('id="pauseBtn"')


def test_dropzone_not_buried_below_voice_row():
    assert HTML.index('id="dropzone"') < HTML.index('class="voice-row"')
    assert HTML.index('id="dropzone"') < HTML.index('id="lateInput"')


def test_drop_anywhere_overlay_wired():
    assert 'id="dropOverlay"' in HTML
    assert 'window.addEventListener("drop"' in HTML


def test_metrics_panel_reads_json_endpoint():
    assert 'fetchJSON("/metrics.json"' in HTML
    assert 'fetchJSON("/metrics",' not in HTML
