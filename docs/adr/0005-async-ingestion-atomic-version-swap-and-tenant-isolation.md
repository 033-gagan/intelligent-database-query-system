# ADR 0005: Asynchronous Ingestion, Atomic Version Swaps, and Multi-Tenant Isolation

- **Status**: Accepted
- **Date**: 2026-12-16

## Context
Uploading multiple multi-page PDFs with layout parsing and Gemini batch embeddings cannot block HTTP request threads. Additionally, updating a document to `v2` must keep `v1` searchable until `v2` succeeds, and every tenant's files, chunks, and conversations must remain strictly isolated.

## Decision
- Store uploaded PDFs in tenant-prefixed MinIO keys (`users/{user_id}/documents/{document_id}/v{n}/{safe_filename}`) and enqueue processing via Redis + Celery (`process_document_version_task`).
- Retry transient `ExternalServiceError` failures with exponential backoff while failing permanent `ValidationAppError`/`NotFoundError` errors immediately.
- Keep `v1` chunks `is_active = TRUE` until `v2` finishes embedding, then atomically deactivate old chunks and activate new `v2` chunks inside a single PostgreSQL transaction (`activate_version_chunks`).
- Enforce `user_id` scoping across JWT auth (`HS256` with `type="access"`), repository queries, storage keys, hybrid search, and conversation endpoints.

## Consequences & Trade-Offs
- **Pros**: Non-blocking `202 Accepted` uploads, zero downtime during revisions, and strong tenant boundaries verified by automated isolation tests.
- **Cons**: Requires running a Celery worker and Redis alongside FastAPI in production (tests exercise the exact `IngestionService` synchronously via `InlineTaskDispatcher`).
