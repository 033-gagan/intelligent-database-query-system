from dataclasses import dataclass
import re

from app.services.pdf_parser import ParsedPage, ParsedTable, _rows_to_markdown

HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\s+[A-Z].{2,80}|[A-Z][A-Z0-9\s\-:&]{3,60})$")


@dataclass
class ChunkDraft:
    page_number: int
    chunk_index: int
    chunk_type: str  # "paragraph" | "table" | "footnote"
    section_title: str | None
    content: str
    table_json: dict | None = None
    footnotes_text: str | None = None


def _detect_heading(paragraph: str) -> str | None:
    first_line = paragraph.splitlines()[0].strip()
    if len(first_line) <= 90 and HEADING_RE.match(first_line):
        return first_line
    return None


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return [c for c in chunks if c]


def _chunk_table(
    table: ParsedTable,
    page_number: int,
    start_index: int,
    section_title: str | None,
    footnotes_text: str | None,
    max_chars: int,
) -> list[ChunkDraft]:
    header_prefix = f"Section: {section_title}\n" if section_title else ""
    footnote_suffix = f"\n\nPage {page_number} Footnotes:\n{footnotes_text}" if footnotes_text else ""
    full_content = f"{header_prefix}Table (Page {page_number}):\n{table.markdown}{footnote_suffix}"

    if len(full_content) <= max_chars * 2 or len(table.raw_rows) <= 2:
        return [
            ChunkDraft(
                page_number=page_number,
                chunk_index=start_index,
                chunk_type="table",
                section_title=section_title,
                content=full_content,
                table_json={"headers": table.headers, "rows": table.rows},
                footnotes_text=footnotes_text,
            )
        ]

    # Split large tables on row boundaries while repeating headers on every chunk.
    body_rows = table.raw_rows[1:]
    drafts: list[ChunkDraft] = []
    batch: list[list[str]] = []
    batch_structs: list[dict[str, str]] = []
    idx = start_index
    for row_idx, row in enumerate(body_rows):
        batch.append(row)
        if row_idx < len(table.rows):
            batch_structs.append(table.rows[row_idx])
        candidate_md = _rows_to_markdown(table.headers, batch)
        if len(candidate_md) >= max_chars or row_idx == len(body_rows) - 1:
            content = f"{header_prefix}Table (Page {page_number}, Part {len(drafts) + 1}):\n{candidate_md}{footnote_suffix}"
            drafts.append(
                ChunkDraft(
                    page_number=page_number,
                    chunk_index=idx,
                    chunk_type="table",
                    section_title=section_title,
                    content=content,
                    table_json={"headers": table.headers, "rows": list(batch_structs)},
                    footnotes_text=footnotes_text,
                )
            )
            idx += 1
            batch = []
            batch_structs = []
    return drafts


class StructureAwareChunker:
    """Chunk parsed PDF pages while preserving tables and linking footnotes."""

    def __init__(self, max_chunk_chars: int = 1600, chunk_overlap_chars: int = 200) -> None:
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap_chars = chunk_overlap_chars

    def chunk_pages(self, pages: list[ParsedPage]) -> list[ChunkDraft]:
        chunks: list[ChunkDraft] = []
        current_section: str | None = None
        chunk_idx = 0

        for page in pages:
            footnotes_text = "\n".join(page.footnotes).strip() or None

            # Group prose paragraphs cleanly up to max_chunk_chars.
            para_buffer: list[str] = []
            buffer_len = 0
            for para in page.paragraphs:
                heading = _detect_heading(para)
                if heading and len(para) < 120:
                    if para_buffer:
                        for piece in _split_long_text(
                            "\n\n".join(para_buffer),
                            self.max_chunk_chars,
                            self.chunk_overlap_chars,
                        ):
                            chunks.append(
                                ChunkDraft(
                                    page_number=page.page_number,
                                    chunk_index=chunk_idx,
                                    chunk_type="paragraph",
                                    section_title=current_section,
                                    content=piece,
                                    footnotes_text=footnotes_text,
                                )
                            )
                            chunk_idx += 1
                        para_buffer = []
                        buffer_len = 0
                    current_section = heading
                    para_buffer.append(para)
                    buffer_len = len(para)
                    continue

                if buffer_len + len(para) + 2 > self.max_chunk_chars and para_buffer:
                    for piece in _split_long_text(
                        "\n\n".join(para_buffer),
                        self.max_chunk_chars,
                        self.chunk_overlap_chars,
                    ):
                        chunks.append(
                            ChunkDraft(
                                page_number=page.page_number,
                                chunk_index=chunk_idx,
                                chunk_type="paragraph",
                                section_title=current_section,
                                content=piece,
                                footnotes_text=footnotes_text,
                            )
                        )
                        chunk_idx += 1
                    para_buffer = []
                    buffer_len = 0

                para_buffer.append(para)
                buffer_len += len(para) + 2

            if para_buffer:
                for piece in _split_long_text(
                    "\n\n".join(para_buffer),
                    self.max_chunk_chars,
                    self.chunk_overlap_chars,
                ):
                    chunks.append(
                        ChunkDraft(
                            page_number=page.page_number,
                            chunk_index=chunk_idx,
                            chunk_type="paragraph",
                            section_title=current_section,
                            content=piece,
                            footnotes_text=footnotes_text,
                        )
                    )
                    chunk_idx += 1

            # Keep tables intact as structured chunks linked to page footnotes.
            for table in page.tables:
                table_chunks = _chunk_table(
                    table=table,
                    page_number=page.page_number,
                    start_index=chunk_idx,
                    section_title=current_section,
                    footnotes_text=footnotes_text,
                    max_chars=self.max_chunk_chars,
                )
                chunks.extend(table_chunks)
                chunk_idx += len(table_chunks)

            # Emit dedicated footnote chunk for direct exception/condition lookup.
            if footnotes_text:
                chunks.append(
                    ChunkDraft(
                        page_number=page.page_number,
                        chunk_index=chunk_idx,
                        chunk_type="footnote",
                        section_title=current_section,
                        content=f"Footnotes & Exceptions (Page {page.page_number}):\n{footnotes_text}",
                        footnotes_text=footnotes_text,
                    )
                )
                chunk_idx += 1

        return chunks
