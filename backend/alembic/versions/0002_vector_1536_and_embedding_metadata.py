"""Upgrade vectors from 768 to 1536 dims, rebuild HNSW index, and store embedding metadata.

Revision ID: 0002_vector_1536_meta
Revises: 0001_initial_schema
Create Date: 2026-12-17 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa

revision: str = "0002_vector_1536_meta"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("document_versions", sa.Column("embedding_model", sa.String(length=128), nullable=True))
    op.add_column("document_versions", sa.Column("embedding_dim", sa.Integer(), nullable=True))
    op.add_column("document_chunks", sa.Column("embedding_model", sa.String(length=128), nullable=True))
    op.add_column("document_chunks", sa.Column("embedding_dim", sa.Integer(), nullable=True))

    op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding DROP NOT NULL")
    op.execute("DROP INDEX IF EXISTS ix_chunks_embedding_hnsw")

    current_type = None
    if not context.is_offline_mode():
        conn = op.get_bind()
        current_type = conn.execute(
            sa.text(
                "SELECT format_type(a.atttypid, a.atttypmod) "
                "FROM pg_attribute a "
                "JOIN pg_class c ON a.attrelid = c.oid "
                "JOIN pg_namespace n ON c.relnamespace = n.oid "
                "WHERE c.relname = 'document_chunks' AND a.attname = 'embedding' "
                "AND n.nspname = current_schema()"
            )
        ).scalar()

    if current_type != "vector(1536)":
        old_dim = 768
        if current_type and current_type.startswith("vector(") and current_type.endswith(")"):
            try:
                old_dim = int(current_type[7:-1])
            except ValueError:
                old_dim = 768

        # Deactivate legacy vectors and clear incompatible embeddings before altering to vector(1536)
        # so old 768-dim and new 1536-dim vectors can never be mixed in search.
        op.execute(
            f"UPDATE document_chunks SET is_active = FALSE, "
            f"embedding_model = COALESCE(embedding_model, 'legacy'), "
            f"embedding_dim = COALESCE(embedding_dim, {old_dim})"
        )
        op.execute(
            f"UPDATE document_versions SET "
            f"embedding_model = COALESCE(embedding_model, 'legacy'), "
            f"embedding_dim = COALESCE(embedding_dim, {old_dim}) "
            f"WHERE is_current = TRUE"
        )
        op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(1536) USING NULL")
    else:
        op.execute(
            "UPDATE document_chunks "
            "SET embedding_model = COALESCE(embedding_model, 'gemini-embedding-001'), "
            "    embedding_dim = COALESCE(embedding_dim, 1536) "
            "WHERE embedding IS NOT NULL"
        )
        op.execute(
            "UPDATE document_versions "
            "SET embedding_model = COALESCE(embedding_model, 'gemini-embedding-001'), "
            "    embedding_dim = COALESCE(embedding_dim, 1536) "
            "WHERE is_current = TRUE AND status = 'ready'"
        )

    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw "
        "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
    )
    op.create_index(
        "ix_chunks_embed_space",
        "document_chunks",
        ["user_id", "is_active", "embedding_model", "embedding_dim"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_embed_space", table_name="document_chunks")
    op.execute("DROP INDEX IF EXISTS ix_chunks_embedding_hnsw")
    op.execute("UPDATE document_chunks SET is_active = FALSE")
    op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(768) USING NULL")
    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw "
        "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
    )
    op.drop_column("document_chunks", "embedding_dim")
    op.drop_column("document_chunks", "embedding_model")
    op.drop_column("document_versions", "embedding_dim")
    op.drop_column("document_versions", "embedding_model")
