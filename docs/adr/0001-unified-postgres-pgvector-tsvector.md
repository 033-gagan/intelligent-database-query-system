# ADR 0001: Unified PostgreSQL 16 + pgvector + TSVECTOR Storage and Alembic Migrations

- **Status**: Accepted
- **Date**: 2026-12-16

## Context
The Intelligent Document Query System requires semantic vector similarity search (`1536`-dimensional `gemini-embedding-001` embeddings), exact lexical keyword search for policy codes, metrics, and dates, relational metadata for multi-tenant documents/versions/conversations, and zero-drift atomic version swaps (`v1` -> `v2`) and document deletions.

## Decision
Use a single PostgreSQL 16 database with:
- `pgvector` (`Vector(1536)`) indexed with an HNSW cosine index (`vector_cosine_ops`)
- Native PostgreSQL `TSVECTOR` (`GENERATED ALWAYS AS ... STORED`) indexed with a `GIN` index
- Relational tables managed by **Alembic** migrations (`backend/alembic/versions/0001_initial_schema.py` and `0002_vector_1536_and_embedding_metadata.py`) with strict `user_id` foreign keys, `UniqueConstraint("document_id", "version_number")` on `document_versions`, and matching GIN/HNSW/embedding-space index declarations on `DocumentChunk.__table_args__` (`alembic check` clean).
- `document_versions` and `document_chunks` store `embedding_model` and `embedding_dim`. Upgrading from `Vector(768)` to `Vector(1536)` marks legacy rows inactive and clears incompatible vectors before rebuilding `ix_chunks_embedding_hnsw`; `ReembedService` (`app/services/reembed.py` / `reembed_stale_versions_task`) idempotently re-embeds stale versions using `RETRIEVAL_DOCUMENT`, while `hybrid_search` restricts queries to matching `(embedding_model, embedding_dim)` so old and new vectors are never mixed.
- Selective-tenant HNSW queries execute `SET LOCAL hnsw.iterative_scan = relaxed_order` (with `hnsw.ef_search = 200` fallback) before vector ranking to avoid post-filter under-recall.

## Alternatives Considered
- **Separate managed or self-hosted vector database (Qdrant / Milvus / Pinecone)**: Increases operational complexity and introduces distributed consistency issues when swapping document versions or deleting tenant data.

## Consequences & Trade-Offs
- **Pros**: Single-transaction ACID swaps when activating `v2` and deactivating `v1` chunks; SQL-enforced `WHERE user_id = :user_id AND is_active = TRUE` before vector/FTS scoring; reproducible schema evolution via `alembic upgrade head`.
- **Cons**: Vertical scaling ceiling compared to sharded dedicated vector engines at tens of millions of chunks; changing `EMBEDDING_DIM` on an existing populated database requires a re-embedding migration.
