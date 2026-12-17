from app.services.chunker import StructureAwareChunker
from app.services.pdf_parser import PDFParser, ParsedPage, ParsedTable, _rows_to_markdown
from tests.fixtures_pdf import make_q1_report_pdf


def test_chunker_preserves_tables_and_links_footnotes():
    pages = PDFParser().parse_bytes(make_q1_report_pdf())
    chunker = StructureAwareChunker(max_chunk_chars=1200, chunk_overlap_chars=150)
    chunks = chunker.chunk_pages(pages)

    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    tbl = table_chunks[0]
    assert tbl.page_number == 1
    assert "| North America | 750 | 410 | 42 |" in tbl.content
    assert tbl.table_json is not None
    assert tbl.table_json["rows"][1]["Region"] == "APAC"
    assert tbl.footnotes_text is not None
    assert "onboarding credit" in tbl.footnotes_text

    footnote_chunks = [c for c in chunks if c.chunk_type == "footnote"]
    assert len(footnote_chunks) == 1
    assert footnote_chunks[0].page_number == 1


def test_chunker_splits_very_large_table_with_repeated_headers():
    headers = ["Item", "Metric", "Notes"]
    raw_rows = [headers] + [[f"Row {i}", str(i * 100), "Detail text " * 6] for i in range(40)]
    large_table = ParsedTable(
        headers=headers,
        rows=[{"Item": r[0], "Metric": r[1], "Notes": r[2]} for r in raw_rows[1:]],
        raw_rows=raw_rows,
        markdown=_rows_to_markdown(headers, raw_rows[1:]),
    )
    page = ParsedPage(page_number=3, paragraphs=[], tables=[large_table], footnotes=["* Important note"])
    chunks = StructureAwareChunker(max_chunk_chars=600).chunk_pages([page])

    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) > 1
    for part in table_chunks:
        assert "| Item | Metric | Notes |" in part.content
        assert "Important note" in (part.footnotes_text or "")
