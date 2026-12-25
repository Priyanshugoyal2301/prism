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


def test_login_in_header_modal_not_bench():
    assert HTML.index('id="headerAuthBtn"') < HTML.index('id="bench"')
    assert 'id="authModal"' in HTML and 'role="dialog"' in HTML
    # account inputs live in the modal, after the bench section
    assert HTML.index('id="authUser"') > HTML.index('id="authModal"')
    assert "Your account" not in HTML


def test_three_step_strip_and_plain_labels():
    assert "STEP 1" in HTML and "Choose documents" in HTML
    assert "Read the cited answer" in HTML
    assert 'id="streamBtn">Ask' in HTML


def test_advanced_collapsed_by_default():
    assert 'id="advancedPanel" hidden' in HTML
    assert 'id="advancedSections" hidden' in HTML
    assert 'id="advancedBtn"' in HTML
    assert HTML.index('id="lateInput"') > HTML.index('id="advancedPanel"')


def test_single_download_answer_menu():
    assert 'id="downloadBtn"' in HTML and "Download answer" in HTML
    assert 'id="downloadMenu" hidden' in HTML
    assert "Export answer" not in HTML
