"""Enable and force PostgreSQL Row-Level Security with non-owner runtime role.

Revision ID: 0003_row_level_security
Revises: 0002_vector_1536_meta
Create Date: 2026-12-17 00:00:00.000000

"""
import os
import re
from typing import Sequence, Union

from alembic import context, op
from sqlalchemy.engine import make_url

revision: str = "0003_row_level_security"
down_revision: Union[str, None] = "0002_vector_1536_meta"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_SAFE_ROLE_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_USER_OWNED_TABLES = (
    "documents",
    "document_versions",
    "document_chunks",
    "conversations",
    "messages",
)


def _resolve_runtime_role() -> tuple[str, str]:
    role = "klarixa_app"
    password = "klarixa_app"
    if not context.is_offline_mode():
        app_url = os.getenv("APP_DATABASE_URL", "").strip()
        if app_url:
            parsed = make_url(app_url)
            if parsed.username:
                role = parsed.username
            if parsed.password:
                password = parsed.password
        role = os.getenv("POSTGRES_APP_USER", role).strip() or role
        password = os.getenv("POSTGRES_APP_PASSWORD", password) or password
    if not _SAFE_ROLE_RE.match(role):
        raise ValueError(f"Unsafe runtime PostgreSQL role name '{role}'.")
    return role, password.replace("'", "''")


def upgrade() -> None:
    role, escaped_pw = _resolve_runtime_role()

    op.execute(
        f"""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') THEN
                CREATE ROLE {role} LOGIN PASSWORD '{escaped_pw}'
                    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS;
            ELSE
                ALTER ROLE {role} WITH LOGIN PASSWORD '{escaped_pw}'
                    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS;
            END IF;
        END
        $$;
        """
    )

    op.execute(f"GRANT USAGE ON SCHEMA public TO {role}")
    op.execute(
        "GRANT SELECT, INSERT, UPDATE, DELETE ON "
        f"users, {', '.join(_USER_OWNED_TABLES)} TO {role}"
    )

    for table in _USER_OWNED_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS {table}_user_isolation ON {table}")
        op.execute(
            f"""
            CREATE POLICY {table}_user_isolation ON {table}
                FOR ALL
                USING (user_id = NULLIF(current_setting('app.current_user_id', true), ''))
                WITH CHECK (user_id = NULLIF(current_setting('app.current_user_id', true), ''))
            """
        )

    op.execute(
        """
        CREATE OR REPLACE FUNCTION klarixa_list_stale_reembed_targets(
            p_target_model TEXT,
            p_target_dim INTEGER
        )
        RETURNS TABLE(version_id VARCHAR, user_id VARCHAR)
        LANGUAGE sql
        STABLE
        SECURITY DEFINER
        SET search_path = public, pg_temp
        AS $$
            SELECT dv.id, dv.user_id
            FROM document_versions dv
            WHERE dv.is_current = TRUE
              AND (
                  dv.status = 'ready'
                  OR EXISTS (
                      SELECT 1
                      FROM document_chunks dc
                      WHERE dc.document_version_id = dv.id
                        AND (
                            dc.embedding IS NULL
                            OR dc.embedding_model IS NULL
                            OR dc.embedding_model <> p_target_model
                            OR dc.embedding_dim IS NULL
                            OR dc.embedding_dim <> p_target_dim
                            OR dc.is_active = FALSE
                        )
                  )
              )
              AND (
                  dv.embedding_model IS NULL
                  OR dv.embedding_model <> p_target_model
                  OR dv.embedding_dim IS NULL
                  OR dv.embedding_dim <> p_target_dim
                  OR EXISTS (
                      SELECT 1
                      FROM document_chunks dc
                      WHERE dc.document_version_id = dv.id
                        AND (
                            dc.embedding IS NULL
                            OR dc.embedding_model IS NULL
                            OR dc.embedding_model <> p_target_model
                            OR dc.embedding_dim IS NULL
                            OR dc.embedding_dim <> p_target_dim
                            OR dc.is_active = FALSE
                        )
                  )
              )
            ORDER BY dv.created_at ASC;
        $$;
        """
    )
    op.execute(
        "REVOKE ALL ON FUNCTION klarixa_list_stale_reembed_targets(TEXT, INTEGER) FROM PUBLIC"
    )
    op.execute(
        f"GRANT EXECUTE ON FUNCTION klarixa_list_stale_reembed_targets(TEXT, INTEGER) TO {role}"
    )


def downgrade() -> None:
    role, _ = _resolve_runtime_role()
    op.execute("DROP FUNCTION IF EXISTS klarixa_list_stale_reembed_targets(TEXT, INTEGER)")
    for table in reversed(_USER_OWNED_TABLES):
        op.execute(f"DROP POLICY IF EXISTS {table}_user_isolation ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') THEN
                REVOKE ALL PRIVILEGES ON users, {', '.join(_USER_OWNED_TABLES)} FROM {role};
                REVOKE USAGE ON SCHEMA public FROM {role};
            END IF;
        END
        $$;
        """
    )
