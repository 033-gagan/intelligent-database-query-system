# Klarixa — Intelligent Document Query System

A multi-tenant, production-oriented **Intelligent Document Query System** that enables users to upload multiple PDFs containing paragraphs, tables, and footnotes, manage document revisions incrementally, and ask contextual natural-language questions with verifiable page-level citations and deterministic numerical reasoning.

---

## Architecture Overview

```mermaid
flowchart TB
    User["User (Browser)"] --> Frontend["React 18 + Vite SPA (Nginx)"]
    Frontend -->|"/api/* (JWT Bearer)"| Backend["FastAPI Backend"]
    Backend --> MinIO["MinIO Object Storage"]
    Backend --> PG[("PostgreSQL 16 + pgvector + FTS")]
    Backend --> Redis["Redis Broker"]
    Redis --> Worker["Celery Worker"]
    Worker --> MinIO
    Worker --> PG
    Worker --> Gemini["Google Gemini API"]
    Backend <--> Gemini
```



See [docs/architecture.md](docs/architecture.md) and [docs/adr/](docs/adr/) for the full architecture breakdown, Architecture Decision Records, trade-offs, and known limitations.
##Architecture Diagram
[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/033-gagan/intelligent-database-query-system?utm_source=readme&utm_medium=badge)

### Key Capabilities
- **Document Management & Versioning**: Multi-PDF upload (`POST /api/documents/upload`), real-time processing status (`pending` → `processing` → `ready`/`failed`, keeping `retrying_*` visible during transient retries), document deletion, and atomic version updates (`POST /api/documents/{id}/versions`) without reprocessing other documents.
- **Layout-Aware PDF Ingestion**: Extracts paragraphs, bordered and borderless tables (Markdown + structured `table_json`), multi-column prose, cross-page continuation tables, and footnotes/exceptions via `pdfplumber` (filtering running page footers, with optional Gemini multimodal OCR fallback for scanned pages).
- **Embeddings, Migration & Rate-Limit Protection**: Uses `gemini-embedding-001` (`output_dimensionality=1536`, L2-normalized) with explicit `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types, sliding-window RPM/TPM throttling (`GEMINI_EMBED_RPM_LIMIT`, `GEMINI_EMBED_TPM_LIMIT`), per-minute `429` wait-and-resume, Alembic `Vector(768)` → `Vector(1536)` upgrade (`0002`), and an idempotent re-embedding job (`ReembedService`).
- **Hybrid Retrieval**: Combines `pgvector` HNSW cosine similarity (`hnsw.iterative_scan`) and PostgreSQL `TSVECTOR` full-text search (`ts_rank_cd`) via Reciprocal Rank Fusion (RRF), multi-document diversity selection (`max_per_doc=4`), and automatic same-page footnote expansion, strictly scoped to matching `(embedding_model, embedding_dim)`.
- **Answer Reliability & Numerical Reasoning**:
  - Gemini JSON schema adherence (`_GeminiGroundedAnswer`) with schema-repair and number-verification retries, plus plain-text rendering with safe bold/list/table formatting (`AnswerCard.jsx`).
  - Page-level citations (`[Document vX, p. Y]`) with expandable verbatim evidence snippets, plus post-generation verification of inline answer numbers (commas, currency, `%`, and `ROUND_HALF_UP` rounding / verified calculation fallback).
  - Explicit separation of **Directly Stated Facts** vs **Verified Calculations** powered by a safe AST mathematical evaluator tool (`calculate`).
  - Automatic cross-document **Conflict Detection** (quoting only verbatim chunk/table-row text in the UI) and strict **Insufficient Information** handling.
  - Persistent multi-turn **Follow-Up Conversations** with query contextualization and an in-flight **Stop** control (`AbortController` + `POST /api/conversations/{id}/questions/{question_id}/cancel` backed by a short-lived user-scoped Redis cancellation flag).
- **Multi-Tenant Isolation & Security**: JWT Bearer auth (`HS256`) with Redis token revocation, per-endpoint rate limiting, non-root containers, MinIO key scoping (`users/{user_id}/documents/...`), SQL `user_id` filters, and PostgreSQL `FORCE ROW LEVEL SECURITY` (`0003`) enforced under non-owner runtime role `klarixa_app` (`NOBYPASSRLS`) via per-transaction `SET LOCAL` (`app.current_user_id`).

---

## Quick Start (Docker Compose)

**Prerequisites:** Git, Docker Desktop (running), internet access, and a Google Gemini API key. Ports `3000`, `8000`, `5432`, `6379`, `9000`, and `9001` must be available.

### 1. Configure Environment
```bash
git clone <your-repository-url>
cd <repository-folder>
cp .env.example .env
```
Open `.env` and set your Google Gemini API key and a strong 32+ character JWT secret (startup refuses placeholder secrets when `ENVIRONMENT=production`):
```env
GEMINI_API_KEY=your-actual-gemini-api-key
JWT_SECRET_KEY=replace-with-a-long-random-secret
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIM=1536
```
> Tip: `backend/app/config.py` defaults `GEMINI_MODEL` to `gemini-3.8-flash`, while `gemini-3.5-flash-lite` is recommended on the free tier because it has a higher daily request limit than the full Flash models.

`docker-compose.yml` runs Alembic migrations (`alembic upgrade head`, `0001`–`0003`) as the schema owner (`DATABASE_URL`) and connects both API and Celery worker via `APP_DATABASE_URL` as the non-owner `klarixa_app` role (`NOBYPASSRLS`).

### 2. Start All Services
```bash
docker compose up --build
```
Services started:
- **React Frontend**: http://localhost:3000
- **FastAPI Backend & OpenAPI Docs**: http://localhost:8000/docs
- **MinIO Console**: http://localhost:9001 (`minioadmin` / `minioadmin`)
- **PostgreSQL (`pgvector`)**: `localhost:5432`
- **Redis**: `localhost:6379`

---

## Demo Video

<[Demo video link](https://drive.google.com/file/d/1oIxmyYADi-JVz5AY4fseMhJMO_9d7tWa/view?usp=sharing)>

---


## Key Technical Decisions

| Decision | Why | Trade-off |
|---|---|---|
| PostgreSQL 16 with `pgvector` and `TSVECTOR` | Single transactional store for metadata, vectors, and keywords | `ts_rank_cd` is not true BM25; sharding needed only at massive scale |
| Hybrid search with RRF + diversity | Matches both exact terms and semantic meaning across docs | No cross-encoder reranker |
| Celery with Redis | PDF parsing and embedding do not block uploads | Two additional infrastructure services |
| MinIO | S3-compatible storage with per-user object keys | Extra container to run locally |
| AST-whitelisted calculator tool | Arithmetic is executed in code, never LLM mental math | Fixed set of supported math operations |
| PostgreSQL `FORCE RLS` + SQL filters | Missed application filter still cannot expose another user's rows | Extra role management and per-transaction `SET LOCAL` context |
| Gemini API (`google-genai`) | Zero local GPU hosting required | Requires internet access and subject to API rate/daily limits |

More detail is in [docs/adr/](docs/adr/).

---

## Known Limitations & Potential Improvements

- **Complex PDF Layouts**: Documents with 3+ columns, borderless text-only tables without numeric rows, or uneven multi-page table splits—and scanned pages when vision OCR is disabled or fails—are not fully handled; occasionally dense prose blocks can be misclassified as tables.
- **Per-Document Chunk Cap**: Hybrid search caps initial diversity selection at `4` chunks per document (`max_per_doc=4` across `top_k=10`), so broad whole-document aggregations may miss lower-ranked passages.
- **Claim-Level Verification Scope**: Inline number checks verify numeric values per cited page, so a real figure from that page attached to the wrong label/year—or non-numeric prose claims outside `direct_facts`/`calculations`—are not semantically fact-checked.
- **Model-Originated "Not Available" Citations**: When the verifier rejects ungrounded citations or unverified numbers it clears `citations=[]`, whereas if Gemini itself outputs `insufficient_information: true` with retrieved chunk citations attached, those citations remain visible.
- **Gemini Free Tier Limits & In-Flight Stop Latency**: Heavy multi-PDF ingestion or repeated Q&A can exhaust Free Tier RPM/daily quotas; clicking **Stop** aborts the HTTP request and sets the Redis cancellation flag before retrieval, retries, repairs, tool calls, and saving, though an already-dispatched single Gemini HTTP request finishes its SDK call before the next checkpoint stops it.
- **Orphaned Storage on Delete Failure & Log Context**: `delete_document` removes Postgres rows before deleting MinIO objects and logs `S3Error` without rolling back, so a storage failure can orphan an object; pre-auth HTTP middleware logs `user_id="-"` during initial upload error paths.
- **Scale, Live QA & Frontend Test Coverage**: Retrieval quality on very large collections and multi-user load throughput have not been benchmarked; frontend component checks rely on Vite builds plus two Node/esbuild SSR checks in `tests/test_phase_fixes.py` (no standalone Vitest/Playwright suite), and live Gemini Q&A tests are manual rather than run in CI.
- **Default Local Credentials**: The local PostgreSQL and MinIO credentials are defaults; production needs strong secrets and unexposed ports.

Possible improvements: cross-encoder reranking, stronger multi-column/table extraction, claim-level entailment checks, load testing on large corpora, and dedicated frontend unit/E2E tests.

---

## Local Development (Without Docker)

> Docker Compose is the primary verified setup; bare-metal execution below requires matching Postgres (`pgvector`), Redis, and MinIO URLs in `.env`. On Windows, run Celery with `--pool=solo`.

### Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```
Run the Celery worker in a separate terminal (use `--pool=solo` on Windows):
```bash
cd backend
celery -A app.workers.celery_app worker --loglevel=info --concurrency=4
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```
The Vite dev server runs at `http://localhost:5173` and proxies `/api/*` to `http://localhost:8000`.

---

## Automated Tests & Offline Evaluation

With Docker Compose services running, run all **53** backend + live Postgres/MinIO/RLS tests inside the backend container:
```bash
docker compose exec -T -e RUN_LIVE_INTEGRATION_TESTS=1 backend pytest -q
```
*(Note: the two Node/esbuild SSR assertions for `AnswerCard.jsx` and `ChatWorkspace.jsx` inside `tests/test_phase_fixes.py` require Node.js + `frontend/node_modules`, so they execute when running `pytest` on the host.)*

Run the **49** offline tests on the host (zero API keys or external services required, using `MockLLMProvider`, `MockEmbeddingProvider`, `InMemoryStorage`, `InMemoryDocumentRepository`, and `InMemoryQuestionCancellationStore`):
```bash
cd backend
pytest
```

Run the **4** live PostgreSQL 16 + MinIO + RLS integration tests from the host (with Docker services up):
```bash
cd backend
RUN_LIVE_INTEGRATION_TESTS=1 pytest tests/test_live_postgres_minio.py
```

Run the standalone offline evaluation suite (`5/5` scenarios):
```bash
cd backend
python -m tests.evaluate_suite
```

Verify the frontend production bundle:
```bash
cd frontend
npm run build
```

### Covered Scenarios
- `tests/test_pdf_parser.py` — Table, paragraph, footnote/exception extraction and corrupt PDF handling.
- `tests/test_chunker.py` — Atomic table chunking, header repetition on large table splits, and footnote linking.
- `tests/test_calculator.py` — Arithmetic, `pct_change`, `cagr`, `avg`, division-by-zero checks, and AST injection rejection.
- `tests/test_embeddings_and_reembed_migration.py` — Env model validation, batched L2-normalized `1536`-dim embeddings, `RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY` task types, and Alembic `0002` + idempotent re-embedding.
- `tests/test_ingestion_versioning.py` — Multi-PDF upload, incremental indexing, atomic `v1` → `v2` revision swap, and deletion cleanup.
- `tests/test_tenant_isolation.py` — Cross-user isolation across documents, downloads, revisions, deletions, hybrid search, and conversations.
- `tests/test_qa_reliability.py` — Citations, cross-period calculations, conflict detection, follow-up turns, and insufficient-information refusal.
- `tests/test_api_end_to_end.py` — Full HTTP register/login, upload, query, revision, and conversation persistence lifecycle.
- `tests/test_hardening_and_migrations.py` & `tests/test_phase_fixes.py` — Alembic DDL (including `FORCE ROW LEVEL SECURITY`), JWT revocation, rate limiting, grounding/number verification & 2-decimal `ROUND_HALF_UP` fallback, verbatim conflict claim quoting, embedding RPM/TPM throttling + `429` resume, in-flight Stop/cancel isolation & UI SSR checks, prompt-injection defense, upload atomicity, and cross-page/footer PDF parsing.
- `tests/test_live_postgres_minio.py` — Live integration tests against PostgreSQL 16 (`pgvector` HNSW + `TSVECTOR`), MinIO, `/api/health/ready`, `768`→`1536` migration + idempotent re-embed, and non-owner `klarixa_app` `FORCE ROW LEVEL SECURITY` cross-tenant enforcement (`RUN_LIVE_INTEGRATION_TESTS=1`).
