import pytest

from app.core.exceptions import ValidationAppError
from app.services.pdf_parser import PDFParser
from tests.fixtures_pdf import make_policy_v1_pdf, make_q1_report_pdf


def test_pdf_parser_extracts_paragraphs_tables_and_footnotes():
    parser = PDFParser()
    pages = parser.parse_bytes(make_q1_report_pdf())

    assert len(pages) == 2
    page1 = pages[0]
    assert page1.page_number == 1
    assert any("1200 thousand USD" in p for p in page1.paragraphs)

    assert len(page1.tables) == 1
    table = page1.tables[0]
    assert table.headers == ["Region", "Revenue (USD K)", "Operating Cost (USD K)", "Active Customers"]
    assert len(table.rows) == 2
    assert table.rows[0]["Region"] == "North America"
    assert table.rows[0]["Revenue (USD K)"] == "750"
    assert "| North America | 750 | 410 | 42 |" in table.markdown

    assert any("onboarding credit of 50 thousand USD" in fn for fn in page1.footnotes)
    assert any("99.95%" in p for p in pages[1].paragraphs)


def test_pdf_parser_detects_policy_exception_footnote():
    parser = PDFParser()
    pages = parser.parse_bytes(make_policy_v1_pdf())

    assert len(pages) == 1
    assert any("30 days" in p for p in pages[0].paragraphs)
    assert any("HIPAA" in fn for fn in pages[0].footnotes)


def test_pdf_parser_rejects_empty_or_corrupt_bytes():
    parser = PDFParser()
    with pytest.raises(ValidationAppError):
        parser.parse_bytes(b"")
    with pytest.raises(ValidationAppError):
        parser.parse_bytes(b"%PDF-1.4\ncorrupt-payload")
