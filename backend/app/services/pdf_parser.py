from collections import Counter
from dataclasses import dataclass, field
import io
import logging
import re
from statistics import median
from typing import Any, Callable

import pdfplumber

from app.core.exceptions import ValidationAppError

logger = logging.getLogger(__name__)

FOOTNOTE_EXPLICIT_RE = re.compile(
    r"^(?:\*+|\[\d+\]|\(\d+\)|Note:|Notes:|Source:|Exception:|Exceptions:|Footnote:)",
    re.IGNORECASE,
)
FOOTNOTE_NUMBERED_RE = re.compile(r"^\d{1,2}[\.\)]\s+")
RUNNING_FOOTER_RE = re.compile(
    r"^(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|\d{1,4})$",
    re.IGNORECASE,
)


@dataclass
class ParsedTable:
    headers: list[str]
    rows: list[dict[str, str]]
    raw_rows: list[list[str]]
    markdown: str


@dataclass
class ParsedPage:
    page_number: int
    paragraphs: list[str] = field(default_factory=list)
    tables: list[ParsedTable] = field(default_factory=list)
    footnotes: list[str] = field(default_factory=list)
    raw_text: str = ""


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _rows_to_markdown(headers: list[str], raw_rows: list[list[str]]) -> str:
    if not headers and not raw_rows:
        return ""
    col_count = max([len(headers)] + [len(r) for r in raw_rows] + [1])
    norm_headers = [h or f"Column {i + 1}" for i, h in enumerate(headers)]
    while len(norm_headers) < col_count:
        norm_headers.append(f"Column {len(norm_headers) + 1}")

    lines = [
        "| " + " | ".join(h.replace("|", "\\|") for h in norm_headers) + " |",
        "| " + " | ".join("---" for _ in norm_headers) + " |",
    ]
    for row in raw_rows:
        padded = list(row) + [""] * (col_count - len(row))
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in padded[:col_count]) + " |")
    return "\n".join(lines)


def _normalize_table(raw_table: list[list[Any]]) -> ParsedTable | None:
    cleaned = [[_clean_cell(cell) for cell in row] for row in raw_table if row]
    cleaned = [row for row in cleaned if any(cell for cell in row)]
    if not cleaned:
        return None

    headers = cleaned[0]
    body_rows = cleaned[1:] if len(cleaned) > 1 else []
    structured_rows: list[dict[str, str]] = []
    for row in body_rows:
        row_dict: dict[str, str] = {}
        for idx, cell in enumerate(row):
            key = headers[idx] if idx < len(headers) and headers[idx] else f"col_{idx + 1}"
            row_dict[key] = cell
        structured_rows.append(row_dict)

    markdown = _rows_to_markdown(headers, body_rows)
    return ParsedTable(
        headers=headers,
        rows=structured_rows,
        raw_rows=cleaned,
        markdown=markdown,
    )


def _word_in_bboxes(word: dict[str, Any], bboxes: list[tuple[float, float, float, float]]) -> bool:
    wx0, wtop, wx1, wbottom = word["x0"], word["top"], word["x1"], word["bottom"]
    cx = (wx0 + wx1) / 2.0
    cy = (wtop + wbottom) / 2.0
    for bx0, btop, bx1, bbottom in bboxes:
        if (bx0 - 2) <= cx <= (bx1 + 2) and (btop - 2) <= cy <= (bbottom + 2):
            return True
    return False


def _group_words_into_lines(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(words, key=lambda w: (round(float(w["top"]), 1), float(w["x0"])))
    lines: list[dict[str, Any]] = []
    for word in ordered:
        top = float(word["top"])
        if not lines or abs(top - lines[-1]["top"]) > 4.0:
            lines.append({"top": top, "words": [word]})
        else:
            lines[-1]["words"].append(word)
    return lines


def _split_two_columns(
    words: list[dict[str, Any]],
    page_width: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Detect clean two-column prose layouts and return (left_words, right_words) if present."""
    if len(words) < 12 or page_width <= 0:
        return None
    mid = page_width * 0.5
    gutter_half = page_width * 0.03
    spanning = [
        w for w in words
        if float(w["x0"]) < (mid - gutter_half) and float(w["x1"]) > (mid + gutter_half)
    ]
    left_words = [w for w in words if float(w["x1"]) <= (mid + gutter_half)]
    right_words = [w for w in words if float(w["x0"]) >= (mid - gutter_half)]
    if spanning and len(spanning) > max(2, int(len(words) * 0.05)):
        return None
    left_lines = _group_words_into_lines(left_words)
    right_lines = _group_words_into_lines(right_words)
    if len(left_lines) >= 3 and len(right_lines) >= 3:
        return left_words, right_words
    return None


def _extract_prose_and_footnotes(
    page: pdfplumber.page.Page,
    table_bboxes: list[tuple[float, float, float, float]],
) -> tuple[list[str], list[str], float | None]:
    words = page.extract_words(extra_attrs=["size"]) or []
    outside_words = [w for w in words if not _word_in_bboxes(w, table_bboxes)]
    if not outside_words:
        return [], [], None

    sizes = [float(w.get("size", 10.0)) for w in outside_words if w.get("size")]
    median_size = median(sizes) if sizes else 10.0
    page_height = float(page.height or 792.0)
    page_width = float(page.width or 612.0)

    # Separate bottom-region / explicit footnote candidates before column ordering so footnotes stay at page bottom.
    raw_lines = _group_words_into_lines(outside_words)
    footnote_words_ids: set[int] = set()
    footnotes: list[str] = []

    for line in raw_lines:
        line_words = sorted(line["words"], key=lambda w: float(w["x0"]))
        text = " ".join(w["text"] for w in line_words).strip()
        if not text:
            continue
        is_bottom_region = line["top"] >= page_height * 0.72
        if is_bottom_region and RUNNING_FOOTER_RE.match(text):
            footnote_words_ids.update(id(w) for w in line_words)
            continue
        avg_size = sum(float(w.get("size", median_size)) for w in line_words) / len(line_words)
        is_smaller_font = avg_size <= median_size * 0.88
        is_explicit_footnote = bool(FOOTNOTE_EXPLICIT_RE.match(text))
        is_numbered_footnote = bool(FOOTNOTE_NUMBERED_RE.match(text)) and line["top"] >= page_height * 0.65

        if is_explicit_footnote or is_numbered_footnote or (is_bottom_region and is_smaller_font):
            footnotes.append(text)
            footnote_words_ids.update(id(w) for w in line_words)

    prose_words = [w for w in outside_words if id(w) not in footnote_words_ids]
    col_split = _split_two_columns(prose_words, page_width)
    column_streams = (
        [_group_words_into_lines(col_split[0]), _group_words_into_lines(col_split[1])]
        if col_split is not None
        else [_group_words_into_lines(prose_words)]
    )

    paragraphs: list[str] = []
    first_prose_top: float | None = None
    for stream in column_streams:
        prose_lines: list[tuple[float, str]] = []
        for line in stream:
            line_words = sorted(line["words"], key=lambda w: float(w["x0"]))
            text = " ".join(w["text"] for w in line_words).strip()
            if text:
                prose_lines.append((line["top"], text))
                if first_prose_top is None or line["top"] < first_prose_top:
                    first_prose_top = line["top"]

        current_para: list[str] = []
        prev_top: float | None = None
        for top, text in prose_lines:
            if prev_top is not None and (top - prev_top) > max(median_size * 1.8, 18.0):
                if current_para:
                    paragraphs.append(" ".join(current_para).strip())
                    current_para = []
            current_para.append(text)
            prev_top = top
        if current_para:
            paragraphs.append(" ".join(current_para).strip())

    # Merge multi-line footnotes if needed, keeping distinct footnote entries.
    merged_footnotes: list[str] = []
    for fn in footnotes:
        starts_new = bool(FOOTNOTE_EXPLICIT_RE.match(fn) or FOOTNOTE_NUMBERED_RE.match(fn))
        if merged_footnotes and not starts_new:
            merged_footnotes[-1] = f"{merged_footnotes[-1]} {fn}"
        else:
            merged_footnotes.append(fn)

    return paragraphs, merged_footnotes, first_prose_top


def _looks_like_borderless_table(norm: ParsedTable) -> bool:
    if len(norm.headers) < 2 or len(norm.rows) < 2:
        return False
    non_empty_headers = sum(1 for h in norm.headers if h.strip())
    if non_empty_headers < 2:
        return False
    populated_rows = sum(1 for row in norm.raw_rows[1:] if sum(1 for c in row if c.strip()) >= 2)
    return populated_rows >= 2 and any(
        re.search(r"\d", cell) for row in norm.raw_rows[1:] for cell in row
    )


def _merge_cross_page_tables(pages: list[ParsedPage], first_table_tops: list[float | None], first_prose_tops: list[float | None]) -> None:
    """Merge continuation tables on page N+1 when they begin before any prose and match column count."""
    for idx in range(1, len(pages)):
        prev_page = pages[idx - 1]
        curr_page = pages[idx]
        if not prev_page.tables or not curr_page.tables:
            continue
        tbl_top = first_table_tops[idx]
        prose_top = first_prose_tops[idx]
        if tbl_top is None or (prose_top is not None and prose_top < tbl_top):
            continue
        prev_tbl = prev_page.tables[-1]
        curr_tbl = curr_page.tables[0]
        if len(prev_tbl.headers) != len(curr_tbl.headers):
            continue
        same_header = [h.lower() for h in prev_tbl.headers] == [h.lower() for h in curr_tbl.headers]
        extra_raw_rows = curr_tbl.raw_rows[1:] if same_header else curr_tbl.raw_rows
        if not extra_raw_rows:
            continue
        merged_raw = prev_tbl.raw_rows + extra_raw_rows
        merged = _normalize_table(merged_raw)
        if merged:
            prev_page.tables[-1] = merged
            curr_page.tables.pop(0)


class PDFParser:
    """Layout-aware PDF parser extracting paragraphs, structured tables, and footnotes."""

    def __init__(self, max_pages: int = 200) -> None:
        self.max_pages = max_pages

    def parse_bytes(
        self,
        pdf_bytes: bytes,
        vision_fallback: Callable[[bytes, int], str | None] | None = None,
    ) -> list[ParsedPage]:
        if not pdf_bytes:
            raise ValidationAppError("Uploaded PDF file is empty.")

        pages: list[ParsedPage] = []
        first_table_tops: list[float | None] = []
        first_prose_tops: list[float | None] = []
        try:
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                if len(pdf.pages) == 0:
                    raise ValidationAppError("PDF contains zero pages.")
                if len(pdf.pages) > self.max_pages:
                    raise ValidationAppError(
                        f"PDF exceeds maximum supported page count ({self.max_pages} pages)."
                    )

                for idx, page in enumerate(pdf.pages, start=1):
                    found_tables = page.find_tables() or []
                    parsed_tables: list[ParsedTable] = []
                    table_bboxes: list[tuple[float, float, float, float]] = []
                    first_tbl_top: float | None = None

                    for tbl in found_tables:
                        raw = tbl.extract()
                        if raw:
                            norm = _normalize_table(raw)
                            if norm:
                                parsed_tables.append(norm)
                                bbox = tuple(tbl.bbox)
                                table_bboxes.append(bbox)
                                if first_tbl_top is None or bbox[1] < first_tbl_top:
                                    first_tbl_top = bbox[1]

                    if not parsed_tables:
                        text_tables = page.find_tables(
                            table_settings={"vertical_strategy": "text", "horizontal_strategy": "text"}
                        ) or []
                        for tbl in text_tables:
                            raw = tbl.extract()
                            if raw:
                                norm = _normalize_table(raw)
                                if norm and _looks_like_borderless_table(norm):
                                    parsed_tables.append(norm)
                                    bbox = tuple(tbl.bbox)
                                    table_bboxes.append(bbox)
                                    if first_tbl_top is None or bbox[1] < first_tbl_top:
                                        first_tbl_top = bbox[1]

                    paragraphs, footnotes, first_prose_top = _extract_prose_and_footnotes(
                        page, table_bboxes
                    )
                    raw_text = (page.extract_text() or "").strip()

                    # Optional Gemini Vision fallback for scanned/image-only pages.
                    has_images = bool(getattr(page, "images", None))
                    needs_vision = not parsed_tables and (
                        (not paragraphs and len(raw_text) < 30)
                        or (has_images and len(raw_text) < 80)
                    )
                    if needs_vision and vision_fallback:
                        try:
                            image = page.to_image(resolution=150).original
                            buf = io.BytesIO()
                            image.save(buf, format="PNG")
                            ocr_text = vision_fallback(buf.getvalue(), idx)
                            if ocr_text:
                                ocr_paras = [p.strip() for p in ocr_text.split("\n\n") if p.strip()]
                                if not paragraphs:
                                    paragraphs = ocr_paras
                                else:
                                    paragraphs.extend(p for p in ocr_paras if p not in paragraphs)
                                raw_text = f"{raw_text}\n\n{ocr_text}".strip() if raw_text else ocr_text
                        except Exception as exc:  # pragma: no cover - optional vision path
                            logger.warning("Vision fallback skipped on page %s: %s", idx, exc)

                    pages.append(
                        ParsedPage(
                            page_number=idx,
                            paragraphs=paragraphs,
                            tables=parsed_tables,
                            footnotes=footnotes,
                            raw_text=raw_text,
                        )
                    )
                    first_table_tops.append(first_tbl_top)
                    first_prose_tops.append(first_prose_top)

                # Filter repeated non-explicit running footers across >= 2 pages.
                if len(pages) >= 2:
                    fn_counts = Counter(
                        fn.strip().lower()
                        for p in pages
                        for fn in p.footnotes
                        if not FOOTNOTE_EXPLICIT_RE.match(fn) and not FOOTNOTE_NUMBERED_RE.match(fn)
                    )
                    repeated = {txt for txt, count in fn_counts.items() if count >= 2}
                    if repeated:
                        for p in pages:
                            p.footnotes = [
                                fn for fn in p.footnotes if fn.strip().lower() not in repeated
                            ]

                _merge_cross_page_tables(pages, first_table_tops, first_prose_tops)
        except ValidationAppError:
            raise
        except Exception as exc:
            raise ValidationAppError(f"Failed to parse PDF document: {exc}") from exc

        return pages
