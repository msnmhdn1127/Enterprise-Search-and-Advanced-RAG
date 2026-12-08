from app.ingestion.parsers import parse_file
from tests.fixtures import HTML, make_docx, make_pdf


def test_pdf_pages_become_sections():
    doc = parse_file("handbook.pdf", make_pdf(["Vacation policy is 25 days", "Sick leave is unlimited"]))
    assert "25 days" in doc.text and "unlimited" in doc.text
    assert [s for _, s in doc.sections] == ["page 1", "page 2"]
    assert doc.title == "handbook"


def test_docx_headings_and_tables():
    doc = parse_file("plan.docx", make_docx("Sales Plan", ["Grow EMEA revenue."]))
    assert "# Sales Plan" in doc.text
    assert "EMEA | Dana" in doc.text
    assert doc.title == "Sales Plan"


def test_html_strips_chrome_and_keeps_structure():
    doc = parse_file("release.html", HTML)
    assert doc.title == "Release process"
    assert "var x" not in doc.text and "Home | About" not in doc.text
    assert "## Rollback" in doc.text
    assert "- Run the rollback job" in doc.text


def test_email():
    raw = (
        b"From: a@corp.com\nTo: b@corp.com\nSubject: Q3 offsite\n"
        b"Date: Mon, 1 Sep 2025 10:00:00 +0000\n\nThe offsite is in Lisbon."
    )
    doc = parse_file("m.eml", raw)
    assert doc.title == "Q3 offsite" and "Lisbon" in doc.text
