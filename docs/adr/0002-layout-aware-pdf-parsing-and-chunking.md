# ADR 0002: Layout-Aware PDF Extraction and Structure-Aware Chunking

- **Status**: Accepted
- **Date**: 2026-12-16

## Context
Financial reports and policy documents mix prose paragraphs, multi-row tables, and bottom-of-page footnotes/exceptions. Standard fixed-character chunking splits tables mid-row and detaches footnotes (such as onboarding credits or regulatory exceptions) from the values they qualify.

## Decision
- Use `pdfplumber` to detect table bounding boxes first, extract tables into both Markdown and structured row/column JSON (`table_json`), and exclude table bounding boxes from prose extraction.
- Classify bottom-region smaller text and explicit footnote/exception markers (`*`, `[1]`, `Note:`, `Exception:`) as `footnotes`, attaching them to every chunk on the same page and emitting a dedicated `footnote` chunk.
- Keep tables atomic when under `2 * max_chunk_chars`; split oversized tables only on row boundaries with column headers repeated on every part.
- Trigger optional Gemini multimodal OCR fallback (`ENABLE_GEMINI_VISION_FALLBACK`) when a page has no parsed tables and either negligible extracted text (`< 30` chars) or embedded images with minimal text (`< 80` chars).

## Alternatives Considered
- **Plain `pypdf` text extraction + fixed 500-token sliding window**: Loses column alignment and detaches policy exceptions from main clauses.

## Consequences & Trade-Offs
- **Pros**: Preserves row/column semantics and ensures policy exceptions stay coupled with retrieved claims.
- **Cons**: Borderless whitespace-aligned tables or complex multi-column magazine layouts may require vision OCR fallback or custom table settings.
