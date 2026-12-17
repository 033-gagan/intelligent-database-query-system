# System Architecture & Technical Decisions

## 1. High-Level Architecture

```mermaid
flowchart TB
    User["User (Browser)"] --> Frontend["React 18 + Vite SPA (Nginx)"]
    Frontend -->|"/api/* (JWT Bearer)"| Backend["FastAPI Backend"]
    Backend --> Auth["JWT Auth & Tenant Context"]
    Backend --> DocsAPI["Document & Version API"]
    Backend --> ChatAPI["Conversational QA API"]

    DocsAPI -->|"Put/Get/Delete PDF"| MinIO["MinIO Object Storage\nusers/{user_id}/documents/{doc_id}/v{n}/"]
    DocsAPI -->|"Persist metadata"| PG[("PostgreSQL 16 + pgvector\nUsers, Docs, Versions, Chunks,\nHNSW Vector + GIN TSVECTOR")]
    DocsAPI -->|"Enqueue task"| Redis["Redis Broker"]

    Redis --> Worker["Celery Worker Pool"]
    Worker -->|"Download PDF"| MinIO
    Worker -->|"Text, Tables, Footnotes"| Parser["pdfplumber Layout Parser\n+ Optional Gemini Vision OCR"]
    Parser --> Chunker["Structure-Aware Chunker"]
    Chunker -->|"Batch Embeddings"| Gemini["Google Gemini API\n(gemini-embedding-001 1536d & gemini-3.8-flash)"]
    Worker -->|"Atomic Version Swap"| PG

    ChatAPI -->|"1. Contextualize follow-up"| Gemini
    ChatAPI -->|"2. Tenant-scoped Hybrid Search\n(pgvector Cosine + FTS ts_rank_cd + RRF)"| PG
    ChatAPI -->|"3. Tool-augmented Synthesis"| Gemini
    Gemini <-->|"4. Deterministic Math"| Calc["Safe AST Calculator Tool"]
```

---

## 2. Key Technical Decisions & Trade-Offs

### 2.1 Unified PostgreSQL + `pgvector` + `TSVECTOR` + Alembic vs. Separate Vector DB
- **Decision**: Use PostgreSQL 16 with `pgvector` (HNSW cosine index, 1536 dimensions) and native `TSVECTOR` (`GIN` index, `GENERATED ALWAYS AS ... STORED`) in one database, evolved via **Alembic** migrations (`backend/alembic/`). See [docs/adr/0001-unified-postgres-pgvector-tsvector.md](adr/0001-unified-postgres-pgvector-tsvector.md).
- **Why**:
  - **Atomic Versioning & Deletion**: Updating a document from `v1` to `v2` or deleting a document updates relational metadata, deactivates/deletes chunks, vectors, and full-text tokens inside a single ACID transaction. Zero stale-vector drift.
  - **Strict Multi-Tenant Filtering**: Every vector and keyword query enforces `WHERE user_id = :user_id AND is_active = TRUE` directly in SQL before scoring.
  - **Operational Simplicity**: One database service to back up and run in Docker Compose.
- **Trade-off**: At tens of millions of chunks, a dedicated distributed vector engine (e.g., Qdrant/Milvus) offers higher sharded throughput, whereas `pgvector` HNSW comfortably handles hundreds of thousands to low millions of chunks per node.

### 2.2 Structure-Aware PDF Extraction (`pdfplumber` + Gemini Vision Fallback)
- **Decision**: Detect table bounding boxes first via `pdfplumber`, extract tables as both Markdown and structured row/column JSON, exclude table regions when extracting prose paragraphs, and classify bottom/marked lines as footnotes attached to every chunk on that page. Fall back to Gemini multimodal page extraction when a page is scanned/image-only.
- **Why**: Standard fixed-size text splitters shatter tables mid-row and separate footnotes/exceptions from the figures they qualify. Keeping tables atomic (or repeating headers across large table splits) and linking same-page footnotes preserves row/column relationships and policy exceptions.
- **Trade-off**: Pure layout heuristics assume standard reading order; complex multi-column magazine layouts or heavily merged scanned tables benefit from enabling `ENABLE_GEMINI_VISION_FALLBACK=true`.

### 2.3 Hybrid Retrieval (Dense + Sparse + RRF + Diversity + Footnote Expansion)
- **Decision**: Combine `pgvector` cosine similarity with PostgreSQL full-text search (`ts_rank_cd` over `websearch_to_tsquery`) via Reciprocal Rank Fusion (`RRF`, $k = 60$), cap per-document dominance (`max_per_doc=4` when selecting top-k), and automatically expand same-page `footnote` chunks.
- **Why**: Dense embeddings capture semantic paraphrases while BM25-style FTS nails exact policy numbers, metric codes, dates, and acronyms. Per-document diversity prevents a single verbose report from crowding out a second reporting period in cross-document comparisons.

### 2.4 Deterministic AST Calculator Tool for Numerical Reasoning
- **Decision**: Expose an AST-whitelisted Python `calculate` tool (`evaluate_expression`) to Gemini via function calling (`+`, `-`, `*`, `/`, `pct_change`, `cagr`, `avg`, `sum`, `min`, `max`, `round`, `sqrt`) rather than relying on LLM token prediction for math.
- **Why**: Eliminates arithmetic hallucinations and lets the response cleanly separate `direct_facts` (verbatim inputs with page citations) from `calculations` (exact formula, inputs, and deterministic output).

### 2.5 Asynchronous Ingestion via Redis + Celery + Atomic Version Swap
- **Decision**: Offload PDF parsing, chunking, and embedding to Celery workers backed by Redis, while storing raw PDFs in tenant-prefixed MinIO keys.
- **Why**: Uploading multiple large PDFs returns HTTP `202 Accepted` immediately; multiple users can upload and query concurrently; revising an existing document keeps `v1` searchable until `v2` finishes embedding and swaps `is_active` atomically.

---

## 3. Known Limitations & Potential Improvements

1. **Cross-Page Tables**: Tables spanning consecutive pages are currently extracted per-page; merging continued tables with matching column headers across page boundaries would improve multi-page financial schedules.
2. **Cross-Encoder Reranking**: Adding a lightweight reranker (or Gemini listwise rerank pass) over top-25 RRF candidates could further boost precision at 1,000+ documents.
3. **Database Migrations**: Schema migrations are managed with Alembic (`backend/alembic/versions/0001_initial_schema.py`) and run automatically in Docker Compose (`alembic upgrade head`).
4. **Rate-Limit Backoff**: Exponential jitter/backoff retry is implemented in `GeminiProvider` and `process_document_version_task`; very large multi-tenant batches would additionally benefit from per-tenant Celery queue quotas.
5. **Streaming Responses**: Adding Server-Sent Events (SSE) for progressive token streaming in `/api/conversations/{id}/ask` would improve perceived latency in the UI.

See [docs/adr/](adr/) for detailed Architecture Decision Records.
