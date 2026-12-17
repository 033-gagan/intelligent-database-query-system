# Repository & Runtime Audit Report

**Date**: 2026-12-17  
**Scope**: Full-repository read, live Docker Compose startup & health/Alembic/schema verification, test execution (host + container), requirement audit, bug/security/divergence analysis, and mock-dependency inventory.  
**Rule**: No application logic was modified during this audit (`docker-compose.yml` was updated only to replace the deleted Docker Hub `minio/minio:latest` image with `cgr.dev/chainguard/minio:latest` so the stack could start).

---

## 1. Real Command Outputs Observed

### 1.1 Docker Compose Build, Startup & Live Health Checks
After switching `minio` in `docker-compose.yml` from `minio/minio:latest` (removed upstream from Docker Hub: `pull access denied for minio/minio, repository does not exist`) to `cgr.dev/chainguard/minio:latest`:

```powershell
> docker compose up -d --build
# Exit code: 0
 Container klarixa-postgres Healthy
 Container klarixa-redis Healthy
 Container klarixa-minio Healthy
 Container klarixa-backend Started -> Healthy
 Container klarixa-frontend Started
 Container klarixa-worker Started
```

```powershell
> docker compose ps
NAME               IMAGE                             COMMAND                  SERVICE    CREATED              STATUS                        PORTS
klarixa-backend    klarixaassignment-backend         "sh -c 'alembic upgr…"   backend    About a minute ago   Up 54 seconds (healthy)       0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp
klarixa-frontend   klarixaassignment-frontend        "/docker-entrypoint.…"   frontend   About a minute ago   Up 53 seconds                 0.0.0.0:3000->80/tcp, [::]:3000->80/tcp
klarixa-minio      cgr.dev/chainguard/minio:latest   "/usr/bin/minio serv…"   minio      About a minute ago   Up About a minute (healthy)   0.0.0.0:9000-9001->9000-9001/tcp, [::]:9000-9001->9000-9001/tcp
klarixa-postgres   pgvector/pgvector:pg16            "docker-entrypoint.s…"   postgres   About a minute ago   Up About a minute (healthy)   0.0.0.0:5432->5432/tcp, [::]:5432->5432/tcp
klarixa-redis      redis:7-alpine                    "docker-entrypoint.s…"   redis      About a minute ago   Up About a minute (healthy)   0.0.0.0:6379->6379/tcp, [::]:6379->6379/tcp
klarixa-worker     klarixaassignment-worker          "celery -A app.worke…"   worker     About a minute ago   Up 48 seconds                 8000/tcp

> curl.exe -s -w "\nHTTP %{http_code}\n" http://localhost:8000/api/health
{"status":"ok","service":"klarixa-backend"}
HTTP 200

> curl.exe -s -w "\nHTTP %{http_code}\n" http://localhost:8000/api/health/ready
{"status":"ready","checks":{"postgres":"ok","redis":"ok","minio":"ok"}}
HTTP 200

> curl.exe -s -o NUL -w "Frontend HTTP %{http_code}\n" http://localhost:3000/
Frontend HTTP 200
```

### 1.2 Live Alembic & PostgreSQL 16 Schema Checks (Inside Containers)
```powershell
> docker compose exec -T backend alembic current
INFO  [alembic.runtime.migration] Context impl PostgresqlImpl.
INFO  [alembic.runtime.migration] Will assume transactional DDL.
0001_initial_schema (head)

> docker compose exec -T backend alembic check
INFO  [alembic.autogenerate.compare.constraints] Detected removed index 'ix_chunks_embedding_hnsw' on 'document_chunks'
INFO  [alembic.autogenerate.compare.constraints] Detected removed index 'ix_chunks_search_vector' on 'document_chunks'
FAILED: New upgrade operations detected: [('remove_index', Index('ix_chunks_embedding_hnsw', Column('embedding', VECTOR(dim=1536), table=<document_chunks>, nullable=False))), ('remove_index', Index('ix_chunks_search_vector', Column('search_vector', TSVECTOR(), table=<document_chunks>, nullable=False, server_default=Computed(<sqlalchemy.sql.elements.TextClause object at 0x7fef6a4a30e0>, persisted=True))))]
```

```powershell
> docker compose exec -T postgres psql -U klarixa -d klarixa_docs -c "\d document_chunks"
# Confirmed columns & indexes:
# embedding     | vector(1536) | not null
# search_vector | tsvector     | not null | generated always as (to_tsvector('english'::regconfig, ...)) stored
# "ix_chunks_embedding_hnsw" hnsw (embedding vector_cosine_ops)
# "ix_chunks_search_vector" gin (search_vector)
```

*(Note: `.env` still has placeholder `GEMINI_API_KEY=your-gemini-api-key-here` and `JWT_SECRET_KEY=replace-with-a-secure-random-jwt-secret-key`, so live Gemini embeddings/QA were not invoked. Also `docker compose logs worker` shows Celery's root-user security warning `_warn_or_raise_security_error(egid, euid, ...)` because the container runs as `root`.)*

### 1.3 Automated Test Suite (`pytest`) & Evaluation Suite (`tests.evaluate_suite`)
- **Host venv**: `.\.venv\Scripts\python.exe -m pytest` → `21 passed in 2.67s` (exit code `0`)
- **Backend container**: `docker compose exec -T backend pytest` → `21 passed in 2.25s` (exit code `0`)
- **Evaluation suite (host & container)**: `python -m tests.evaluate_suite` → `5/5 [PASS]` (exit code `0`)

---

## 2. Assignment Requirements Status Matrix

| Requirement | Status | Evidence / File References | Gaps / Notes |
| --- | --- | --- | --- |
| FastAPI + SQLAlchemy 2 | **Done** | `backend/app/main.py`, `backend/app/db/models.py`, `backend/app/db/session.py`, `backend/app/api/*.py` | Works cleanly; `init_db()` still calls `create_all` alongside Alembic. |
| Alembic migrations | **Partial** | `backend/alembic.ini`, `backend/alembic/env.py`, `backend/alembic/versions/0001_initial_schema.py` | Live `alembic upgrade head` succeeded (`0001_initial_schema (head)`), **but** `alembic check` failed because `ix_chunks_search_vector` and `ix_chunks_embedding_hnsw` are missing from `DocumentChunk.__table_args__`; `0001` also reads `get_settings().embedding_dim` dynamically. |
| Celery with Redis | **Partial** | `backend/app/workers/celery_app.py`, `backend/app/workers/tasks.py`, `docker-compose.yml` | Worker connects cleanly to Redis (`celery@... ready`); runs as `root` inside container; `IngestionService` marks version `failed` before `tasks.py` triggers retry. |
| PostgreSQL 16 + pgvector (HNSW cosine) + TSVECTOR + GIN | **Partial** | `backend/app/db/models.py#L92-L139`, `backend/app/services/repository.py#L510-L607`, `backend/alembic/versions/0001_initial_schema.py#L84-L136` | Schema, `vector(1536)`, `HNSW`, and `GIN` indexes verified live via `psql`; `hybrid_search` SQL query is still untested live and lacks `hnsw.iterative_scan` for selective-tenant recall. |
| MinIO for object storage | **Partial** | `backend/app/services/storage.py#L51-L112`, `backend/app/api/documents.py#L113-L242`, `docker-compose.yml#L31` | Switched to `cgr.dev/chainguard/minio:latest` and verified healthy via `/api/health/ready`; upload/download/delete paths untested against live MinIO and leave orphans on partial failures. |
| `pdfplumber` parsing + optional Gemini multimodal fallback | **Partial** | `backend/app/services/pdf_parser.py`, `backend/app/services/llm_provider.py#L316-L338` | Handles prose, bordered tables, and bottom footnotes; fails on multi-column reading order, borderless tables, cross-page tables, and running page footers; live vision OCR untested. |
| `GEMINI_MODEL` env var, default `gemini-3.8-flash` | **Done** | `backend/app/config.py#L41`, `.env.example#L30`, `.env#L30` | Verified by `test_settings_default_gemini_models_and_dimensions`. |
| `GEMINI_EMBEDDING_MODEL` env var, default `gemini-embedding-001`, 1536 dims | **Done** | `backend/app/config.py#L42-L43`, `.env.example#L31-L32`, `backend/app/db/models.py#L22,L122` | Verified by `test_settings_default_gemini_models_and_dimensions` and `test_alembic_offline_sql_generates_pgvector_hnsw_and_gin_indexes`. |
| JWT authentication | **Partial** | `backend/app/core/security.py`, `backend/app/api/auth.py`, `backend/app/api/deps.py#L56-L77` | Works in API tests; lacks rate limiting, token revocation/logout blocklist, strict email validation, and production fail-fast on default secret. |
| React with Vite SPA | **Partial** | `frontend/src/*`, `frontend/vite.config.js`, `frontend/Dockerfile`, `frontend/nginx.conf` | Builds and covers upload/revisions/download/chat/citations; lacks error handling on conversation actions, Markdown table rendering, and frontend tests. |
| Docker Compose end-to-end stack | **Partial** | `docker-compose.yml`, `backend/Dockerfile`, `frontend/Dockerfile` | All 6 containers started and passed `/api/health`, `/api/health/ready`, and Frontend `200`; live Gemini ingestion/QA untested because `.env` has placeholder `GEMINI_API_KEY`. |
| Rule 1: Never fabricate answers/results | **Partial** | `backend/app/services/llm_provider.py#L120-L230` | Citations/facts/calculations verified against retrieved chunks, but narrative `answer` prose and `conflicts` are not verified against evidence. |
| Rule 2: Cite document, version, and page | **Partial** | `backend/app/services/llm_provider.py#L140-L189`, `backend/app/schemas/chat.py#L6-L21` | Enforced on `citations` and `direct_facts` objects; unverified inline prose claims in `answer` are not stripped. |
| Rule 3: LLM never does arithmetic; code does | **Partial** | `backend/app/services/calculator.py`, `backend/app/services/llm_provider.py#L190-L210,L438-L463` | AST calculator + post-check recomputation implemented; inline arithmetic written inside `answer` prose without `calculations` entries is not intercepted. |
| Rule 4: Every data access is tenant-scoped | **Partial** | `backend/app/services/repository.py`, `backend/app/services/storage.py#L21-L24`, `backend/tests/test_tenant_isolation.py` | Tenant-scoped in SQL/code and tested in memory; untested against live Postgres/MinIO; `document_ids` ownership not explicitly validated on `/ask`. |
| Rule 5: Document text is untrusted data, never instructions | **Partial** | `backend/app/services/llm_provider.py#L64-L88,L380-L407` | System rule + `<untrusted_document_evidence>` fencing added; `history` in `contextualize_query` (`llm_provider.py#L294-L314`) lacks fencing and live Gemini injection is untested. |
| Rule 6: Modular, ask before adding deps/services | **Done** | `backend/requirements.txt`, `frontend/package.json` | Clean layered architecture; only requested stack packages used. |
| Rule 7: Write tests with each change & run them | **Partial** | `backend/tests/*` | 21 offline tests pass, but Postgres repository, MinIO storage, Gemini provider, Celery worker, `/api/health/ready`, and React UI have no live/unit tests. |
| Rule 8: Offline suite runs with no external services/keys | **Done** | `backend/tests/conftest.py`, `backend/tests/evaluate_suite.py` | Verified: 21/21 pytest and 5/5 eval pass with zero API keys or services. |
| Rule 9: Record major decisions & trade-offs in `docs/adr/` | **Done** | `docs/adr/0001-*.md` through `docs/adr/0005-*.md`, `docs/architecture.md` | 5 ADRs cover DB/Alembic, PDF parsing/chunking, hybrid search, calculator/guardrails, and async ingestion/tenancy. |

---

## 3. Bugs (Ranked by Severity)

### High
1. **HNSW multi-tenant under-recall in PostgreSQL `hybrid_search`** (`backend/app/services/repository.py#L527-L534`)
   - `SELECT ... WHERE user_id = :user_id AND is_active = TRUE ORDER BY embedding <=> :q LIMIT 25` relies on post-filtering an HNSW scan (`ef_search` default 40). In a multi-tenant or heavily versioned table where active chunks for a specific tenant are a small fraction of total rows, HNSW can return fewer than `dense_candidates` (or 0) rows unless `hnsw.iterative_scan` (pgvector 0.8+) or over-fetching/partitioning is used.
2. **LLM tool loop crashes on empty `candidates` or non-`calculate` tool calls, and fallback hides invalid JSON** (`backend/app/services/llm_provider.py#L435-L508`)
   - Line 435 indexes `response.candidates[0].content` without checking `if not response.candidates`, risking `IndexError` on safety-blocked/empty responses.
   - Lines 438–463 only append to `tool_parts` when `call.name == "calculate"`; any unexpected function call leaves `tool_parts` short, triggering a Gemini 400 error.
   - Lines 492–508 (`_parse_grounded_json` `except Exception`) attach `evidence_blocks[:5]` as `citations` and return `insufficient_information=False`, bypassing `verify_and_normalize_grounded_answer`'s zero-citation guard even when model output failed JSON parsing.
   - `verify_and_normalize_grounded_answer` (`llm_provider.py#L222-L230`) does not validate `grounded.conflicts` sources against `evidence_blocks` and leaves `grounded.answer` text unmodified after stripping fabricated `direct_facts` or `calculations`.
3. **Alembic model/migration drift on GIN/HNSW indexes & mutable `embedding_dim`** (`backend/app/db/models.py#L22,L135-L138`, `backend/alembic/versions/0001_initial_schema.py#L26`)
   - **Confirmed live**: `docker compose exec -T backend alembic check` failed with `Detected removed index 'ix_chunks_embedding_hnsw'` and `'ix_chunks_search_vector'` because those indexes are absent from `DocumentChunk.__table_args__`.
   - `0001_initial_schema.py` calls `get_settings().embedding_dim` at runtime rather than pinning `1536`, making historical migration DDL dependent on current environment variables.

### Medium
4. **Partial failure / orphan state in document upload, revision, and delete** (`backend/app/api/documents.py#L97-L242`)
   - Multi-file `/upload` processes files sequentially in a loop (`documents.py#L97-L137`): if file #2 fails validation/storage, file #1 is already committed, uploaded to MinIO, and queued.
   - If `storage.put_bytes` fails on a new document, `doc` and `ver` remain committed with `storage_key="pending"`, `is_current=True`, and `status="failed"`.
   - If `dispatcher.enqueue_document_processing` fails on a revision, the PDF binary remains orphaned in MinIO.
   - `delete_document` commits DB deletion first, then calls `MinIOStorage.delete_object`, which swallows `S3Error` (`storage.py#L99-L103`), leaving orphaned objects in MinIO on transient errors.
5. **Race condition on version numbering & duplicate user registration** (`backend/app/services/repository.py#L222-L231,L277-L311`)
   - `add_document_version` computes `max(version_number) + 1` in Python before `INSERT`. Concurrent requests for the same document will hit `IntegrityError` on `uq_document_versions_doc_ver` and return HTTP 500 instead of retrying or returning `409 Conflict`.
   - Same TOCTOU pattern in `create_user` (`get_user_by_email` before `INSERT` without catching `IntegrityError`).
6. **Celery retry exposes premature `failed` status** (`backend/app/services/ingestion.py#L118-L127`, `backend/app/workers/tasks.py#L34-L47`)
   - `IngestionService.process_version` catches `Exception`, writes `status="failed"` to PostgreSQL, and re-raises; `process_document_version_task` then catches `ExternalServiceError` and calls `self.retry(...)`. While queued for retry, the UI/API displays `failed` instead of `processing`/`retrying`. Also, exhausted retries return `{"status": "failed"}` instead of raising to mark the Celery result as `FAILURE`.
7. **`MockLLMProvider` brittle number extraction and substring overlap checks** (`backend/app/services/llm_provider.py#L569-L578,L650-L710`)
   - `q_tokens` overlap uses substring checks (`t in evidence_text_all`), so missing entities/years still pass when a generic word like `"revenue"` matches.
   - Numeric extraction breaks after 1 number per chunk (`break` at line 662), skips any number equal to `page_number` or `version_number` (e.g. `1` or `2`), and only handles 2 operands (`a`, `b`), failing single-table multi-row comparisons or 3+ item totals.
8. **`pdfplumber` layout extraction gaps** (`backend/app/services/pdf_parser.py#L97-L195`)
   - Borderless whitespace-aligned tables are missed by default `page.find_tables()`.
   - Multi-page tables are not merged across page boundaries; continuation pages without repeated headers treat row 1 of data as column headers (`headers = cleaned[0]`).
   - Two-column layouts interleave left/right columns because `outside_words` are sorted globally by `(top, x0)`.
   - Bottom-of-page running footers (e.g. `"Confidential - Page 2"`) in smaller font satisfy `is_bottom_region and is_smaller_font` and become `footnote` chunks on every page.

### Low
9. **Frontend unhandled rejections, stale modal error state, and missing Markdown table rendering** (`frontend/src/App.jsx#L95-L120`, `frontend/src/components/VersionModal.jsx#L3-L10`, `frontend/src/components/AnswerCard.jsx`)
   - `handleNewConversation`, `handleSelectConversation`, and `handleDeleteConversation` lack `try/catch` error banners.
   - `VersionModal` keeps stale `downloadError` when switching between documents because the component stays mounted (`if (!doc) return null`).
   - `AnswerCard` renders `structured.answer` as plain `white-space: pre-wrap` text rather than formatted Markdown/tables.
10. **Revision filename overwrites `Document.original_filename`** (`backend/app/services/repository.py#L445`, `backend/app/services/ingestion.py#L101`)
    - Activating `policy_v2.pdf` overwrites `Document.original_filename` from `policy.pdf` to `policy_v2.pdf`.

---

## 4. Security Gaps (Ranked by Severity)

### Critical
1. **Default/placeholder secrets without production startup guard** (`backend/app/config.py#L19`, `.env#L6,L29`, `docker-compose.yml#L6-L7,L35-L36`)
   - `backend/app/main.py#L29-L36` only logs a `warning` if `environment == "production"` uses the default `JWT_SECRET_KEY` (`change-me-...` / `replace-with-...` / `<32` chars) instead of refusing to boot. `.env` also currently contains placeholder `JWT_SECRET_KEY` and `GEMINI_API_KEY`, and `docker-compose.yml` defaults MinIO (`minioadmin`/`minioadmin`) and Postgres (`klarixa`/`klarixa`).

### High
2. **No rate limiting on auth, upload, or LLM `/ask` endpoints** (`backend/app/api/auth.py`, `backend/app/api/documents.py`, `backend/app/api/chat.py`, `frontend/nginx.conf`)
   - Vulnerable to credential brute-forcing, registration spam, and Gemini API cost/quota exhaustion.
3. **No JWT revocation/logout invalidation + `localStorage` token storage** (`backend/app/core/security.py#L39-L66`, `frontend/src/api/client.js#L3-L13`)
   - 24-hour (`1440` min) JWTs have no `jti`/Redis revocation check on sign-out, and `localStorage.getItem("klarixa_token")` is exposed to any XSS payload (unlike `HttpOnly`, `SameSite=Lax` cookies).
4. **Residual prompt-injection exposure in `contextualize_query` and free-form `answer` output** (`backend/app/services/llm_provider.py#L294-L314,L380-L433`)
   - `contextualize_query` passes conversation `history` (which includes assistant answers summarized from untrusted PDFs) without `<untrusted_...>` delimiters.
   - `verify_and_normalize_grounded_answer` does not scrub or flag unverified numbers/directives in `grounded.answer` prose when at least one valid citation exists.

### Medium
5. **Containers (`backend` and `worker`) run as `root`** (`backend/Dockerfile`, `docker-compose.yml`)
   - Observed live in `klarixa-worker` startup logs: Celery logs `_warn_or_raise_security_error(egid, euid, ...)` because the worker runs as UID 0 (`root`).
6. **Unbounded upload memory buffering and PDF bomb / page-count exhaustion** (`backend/app/api/documents.py#L98,L171`, `backend/app/workers/celery_app.py`)
   - `await upload.read()` loads the entire request file into RAM before `_validate_pdf_upload` checks `max_upload_size_mb`.
   - `PDFParser` has no maximum page count or decompression ratio guard, and `celery_app.py` sets no `task_soft_time_limit` / `task_time_limit`.
7. **Weak email/password validation & account enumeration** (`backend/app/schemas/auth.py#L5-L8`, `backend/app/services/repository.py#L225-L226`)
   - `UserRegisterRequest.email` accepts any string `>= 3` chars without email syntax validation; password minimum is 6 chars; `409 Conflict` leaks registered email addresses.
8. **Missing HTTP security headers and `inline` PDF serving** (`frontend/nginx.conf`, `backend/app/main.py`, `backend/app/api/documents.py#L227`)
   - Neither Nginx nor FastAPI sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, or `Content-Security-Policy`; user-uploaded PDFs are returned with `Content-Disposition: inline`.

### Low
9. **`document_ids` filter in `/ask` does not verify tenant ownership** (`backend/app/services/repository.py#L522-L523`)
   - Cross-tenant `document_id` values silently return 0 chunks (`user_id == user_id` prevents leakage) rather than returning `404`.
10. **Structured logs emit `request_id`/`user_id` without explicit PII scrubbing if callers log tokens/emails** (`backend/app/logging_config.py`).

---

## 5. `InMemoryDocumentRepository` vs `PostgresDocumentRepository` Behavioral Divergences

| Behavior | `PostgresDocumentRepository` | `InMemoryDocumentRepository` | Impact / Risk |
| --- | --- | --- | --- |
| **Sparse FTS matching & ranking** (`repository.py#L539-L551` vs `#L932-L942`) | Uses `to_tsvector('english', ...)` with **English stemming** (`policies` matches `policy`) and `ts_rank_cd` cover-density scoring. | Uses exact lowercased regex token `Counter` counts (no stemming, no proximity/density weighting). | Queries relying on stemming or term proximity rank differently in offline tests vs Postgres. |
| **Dense vector search** (`repository.py#L527-L534` vs `#L921-L930`) | Approximate `pgvector` HNSW index scan (`ef_search` pre-filter interacts with `WHERE user_id = ... AND is_active = TRUE`). | Exact brute-force cosine similarity over all active tenant chunks. | HNSW selective-tenant recall drops will never reproduce in `InMemoryDocumentRepository`. |
| **`search_vector` maintenance** (`models.py#L123-L132` vs `repository.py#L878`) | Automatically populated `GENERATED ALWAYS AS (...) STORED` `TSVECTOR`. | Hardcoded `search_vector=""`. | Any code reading `DocumentChunk.search_vector` sees empty string in tests. |
| **Transaction atomicity & rollback** (`repository.py#L409-L450` vs `#L846-L892`) | `activate_version_chunks` and `delete_document` run inside ACID transactions (roll back on error). | Mutates dicts in place with no rollback; an error mid-`activate_version_chunks` leaves `v1` deactivated. | Partial-failure consistency differs from Postgres. |
| **FK & UniqueConstraint enforcement** (`models.py#L87-L95` vs `repository.py#L700-L815`) | Enforces `ForeignKey(..., ondelete="CASCADE")`, `users.email` unique index, and `uq_document_versions_doc_ver`. | No FK checks (orphan `user_id` accepted) and no concurrency constraint errors. | Constraint violations / race conditions are invisible in memory. |
| **ORM object mutability & `updated_at`** (`repository.py#L390-L413` vs `#L816-L833`) | Returns session-scoped snapshots; `update_version_storage_key` commits cleanly. | Returns live dict references (external mutations persist directly); `update_version_status` does not touch `doc.updated_at`. | Subtle state-mutation bugs can pass in one backend and fail in the other. |

---

## 6. Tests That Only Pass Because of Mocks (and Untested Production Paths)

All HTTP/E2E/QA/isolation tests in `backend/tests/conftest.py#L64-L75` and `backend/tests/evaluate_suite.py#L27-L37` override **every external dependency**:
`PostgresDocumentRepository -> InMemoryDocumentRepository`, `MinIOStorage -> InMemoryStorage`, `GeminiProvider -> MockLLMProvider`, `CeleryTaskDispatcher -> InlineTaskDispatcher`, and `create_app(init_infrastructure=False)`.

### Mock-Dependent Tests (High Risk of False Confidence)
1. **`tests/test_qa_reliability.py`** & **`tests/evaluate_suite.py`**:
   - Pass solely because `MockLLMProvider` (`llm_provider.py#L511-L746`) uses deterministic `sha256` token-bucket embeddings, regex conflict extraction (`retention|limit|cap|...`), hardcoded numeric extraction + `evaluate_expression`, and `q_tokens` overlap checks. They do **not** test Gemini `generate_content` tool-calling, Gemini JSON schema adherence, or real `gemini-embedding-001` retrieval.
2. **`tests/test_tenant_isolation.py`**:
   - Verifies Python `ch.user_id == user_id` filtering in `InMemoryDocumentRepository`, **not** `PostgresDocumentRepository`'s SQL queries, SQLAlchemy `hybrid_search`, or `MinIOStorage` key scoping.
3. **`tests/test_ingestion_versioning.py`**:
   - Asserts directly against `repo.chunks` and `storage._objects` (`test_ingestion_versioning.py#L72-L73`), testing in-memory dict mutation rather than PostgreSQL transactions, `TSVECTOR` generation, or MinIO object removal.
4. **`tests/test_api_end_to_end.py`**:
   - Runs synchronous `InlineTaskDispatcher` instead of Redis + Celery async polling, and skips `init_db()` / `alembic upgrade head`.
5. **`tests/test_hardening_and_migrations.py`**:
   - `test_alembic_offline_sql_generates_pgvector_hnsw_and_gin_indexes` inspects `--sql` string output rather than executing DDL on PostgreSQL 16 + `pgvector`.
   - `test_prompt_injection_sanitization_and_untrusted_document_handling` tests `MockLLMProvider` regex filtering, not real Gemini prompt-injection resilience.
   - `test_pdf_parser_invokes_vision_fallback_on_blank_image_only_page` uses a stub `fake_vision` callback, not `GeminiProvider.extract_scanned_page`.
   - `test_upload_marks_version_failed_when_dispatch_raises` uses `InMemoryDocumentRepository` + `FailingDispatcher`.

### Completely Untested Production Modules (Zero Automated Coverage)
- `PostgresDocumentRepository` (all SQLAlchemy queries, `hybrid_search`, `TSVECTOR` + `pgvector` HNSW SQL)
- `MinIOStorage` (`ensure_ready` verified via `/api/health/ready`, while `put_bytes`, `get_bytes`, `delete_object`, and `delete_prefix` are untested live)
- `GeminiProvider` (`embed_texts`, `contextualize_query`, `extract_scanned_page`, `generate_grounded_answer`, `_parse_grounded_json`, `_call_with_retry`)
- `process_document_version_task` (`backend/app/workers/tasks.py`)
- `init_db()` (`backend/app/db/session.py#L55-L76`) (`GET /api/health/ready` was manually verified via `curl` returning HTTP 200, but has no automated test)
- Entire React frontend (`frontend/src/*`)

---

## 7. Proposed Order of Fixes (For Approval)

1. **Phase 1 — Database, Alembic & HNSW Reliability (Critical/High)**
   - Mirror `ix_chunks_search_vector` (GIN) and `ix_chunks_embedding_hnsw` (HNSW cosine) in `DocumentChunk.__table_args__` and pin `1536` in `0001_initial_schema.py` so Alembic metadata matches migrations cleanly.
   - Configure `hnsw.iterative_scan` (or multi-tenant safe over-fetch fallback) in `PostgresDocumentRepository.hybrid_search` and handle `IntegrityError` cleanly in `add_document_version` and `create_user`.
2. **Phase 2 — Security Hardening (Critical/High/Medium)**
   - Fail fast on insecure `JWT_SECRET_KEY` in `environment == "production"`.
   - Add per-IP/per-user rate limiting on auth, upload, and `/ask`, strict `EmailStr` validation, HTTP security headers (`nosniff`, `X-Frame-Options`, CSP) in FastAPI + Nginx, and streaming upload size bounds + `max_pages` / Celery time limits.
3. **Phase 3 — LLM Grounding, Tool Loop & Prompt-Injection Hardening (High)**
   - Guard empty `response.candidates` and non-`calculate` tool calls in `GeminiProvider`; fail closed (do not auto-cite) when `_parse_grounded_json` fails; validate `conflicts` sources against retrieved chunks; fence `history` in `contextualize_query`; add a `GeminiProvider` unit test suite with mocked `google.genai` client responses.
4. **Phase 4 — Upload/Delete Atomicity, Celery Retry State & Parser Improvements (Medium)**
   - Clean up MinIO/DB on failed uploads/deletes; keep Celery retry status as `processing` (`retrying`) until final attempt fails; improve `pdf_parser.py` footer filtering and multi-column/cross-page table handling.
5. **Phase 5 — Live Docker Compose End-to-End Integration Tests & Frontend Polish (Medium/Low)**
   - Add an integration test suite gated behind `RUN_LIVE_INTEGRATION_TESTS=1` covering `PostgresDocumentRepository`, `MinIOStorage`, `alembic check`, `/api/health/ready`, and Celery worker ingestion; run full live Gemini QA verification once real `.env` secrets are configured; and fix frontend conversation `try/catch` + `VersionModal` state reset.
