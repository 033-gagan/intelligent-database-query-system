from collections.abc import Generator
import logging

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


_engine = None
_SessionLocal = None


def reset_db_state() -> None:
    """Dispose cached SQLAlchemy engine/session factory (used by tests after URL changes)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


def set_session_rls_user(
    db: Session,
    user_id: str | None,
    *,
    lock: bool = False,
) -> None:
    """Bind per-transaction PostgreSQL RLS user context via SET LOCAL (`set_config(..., true)`)."""
    if lock:
        db.info["rls_user_id"] = user_id
        db.info["rls_locked"] = True
    elif db.info.get("rls_locked"):
        return
    else:
        db.info["rls_user_id"] = user_id

    bind = db.get_bind()
    if bind is None or bind.dialect.name != "postgresql":
        return
    if db.in_transaction():
        effective = db.info.get("rls_user_id") or ""
        db.execute(
            text("SELECT set_config('app.current_user_id', :uid, true)"),
            {"uid": str(effective)},
        )


@event.listens_for(Session, "after_begin")
def _apply_rls_on_begin(session: Session, _transaction, connection) -> None:
    if connection.dialect.name != "postgresql":
        return
    uid = session.info.get("rls_user_id")
    connection.execute(
        text("SELECT set_config('app.current_user_id', :uid, true)"),
        {"uid": str(uid) if uid else ""},
    )


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(
            settings.runtime_database_url,
            pool_pre_ping=True,
            pool_size=10,
            max_overflow=20,
        )
    return _engine


def get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            bind=get_engine(),
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    return _SessionLocal


def get_db() -> Generator[Session, None, None]:
    """FastAPI database session dependency."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.info.pop("rls_user_id", None)
        db.info.pop("rls_locked", None)
        db.close()


def init_db() -> None:
    """Verify PostgreSQL connectivity and ensure tables/indexes exist when unmigrated."""
    from app.db import models  # noqa: F401

    settings = get_settings()
    engine = get_engine()
    if engine.dialect.name == "postgresql":
        required_tables = {
            "users",
            "documents",
            "document_versions",
            "document_chunks",
            "conversations",
            "messages",
        }
        existing_tables = set(inspect(engine).get_table_names())
        if required_tables.issubset(existing_tables):
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("PostgreSQL tables already initialized; skipping DDL on runtime role.")
            return

    admin_engine = (
        create_engine(settings.database_url, pool_pre_ping=True)
        if settings.app_database_url
        else engine
    )
    try:
        with admin_engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(bind=admin_engine)
        with admin_engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_chunks_search_vector "
                    "ON document_chunks USING GIN (search_vector)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw "
                    "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )
    finally:
        if admin_engine is not engine:
            admin_engine.dispose()
    logger.info("PostgreSQL database and pgvector/FTS indexes initialized.")
