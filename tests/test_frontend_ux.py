"""UX P0 regressions: console near top, answer before cards, honest claims."""
from pathlib import Path

HTML = (Path(__file__).parent.parent / "frontend" / "index.html").read_text()


def test_console_before_decorative_blocks():
    bench = HTML.index('id="bench"')
    assert bench < HTML.index('class="ticker"')
    assert bench < HTML.index('class="wave"')
    assert bench < HTML.index('class="proof"')
    assert bench < HTML.index('class="arch"')


def test_answer_before_source_cards():
    assert HTML.index('id="answerBody"') < HTML.index('id="cards"')


def test_no_stale_claims():
    assert "Hallucinated citations" not in HTML
    assert "% support" not in HTML
    assert "word match" in HTML
    assert "BM25+BGE+FAISS" not in HTML
    assert "keyword search in this demo" in HTML.lower()


def test_internal_ids_hidden():
    assert "Source document" in HTML
    assert "(context:" not in HTML.split("function plainText")[0].split("renderCards")[-1]
    assert '"Search " + cardNo' in HTML


def test_example_chips_run_immediately():
    assert "els.streamBtn.click()" in HTML


def test_export_copy_and_notes():
    assert 'id="exportCopyBtn"' in HTML
    assert "Includes your question, the answer and its sources" in HTML
    assert "non-Latin" in HTML


def test_late_detail_plain_label():
    assert "Add a detail" in HTML
    assert "Send late detail" not in HTML


def test_no_synthetic_wording_and_primary_path():
    html = open("frontend/index.html").read()
    assert "synthetic" not in html.lower()
    assert "demo documents" in html.lower()
    assert "only the demo documents are samples" in html
    assert "Tap one to see it work" in html
    assert "Use your own documents" in html
    # pace control lives in Advanced, not competing above the answer
    assert html.index('id="speedSel"') > html.index('id="advancedPanel"')
