import logging
import math
import os

from app.config import get_settings
from app.core.exceptions import ExternalServiceError, NotFoundError, ValidationAppError
from app.db.session import get_session_factory
from app.logging_config import configure_logging
from app.services.ingestion import IngestionService
from app.services.llm_provider import (
    GeminiEmbeddingProvider,
    GeminiProvider,
    is_per_minute_rate_limit_error,
    parse_retry_delay_seconds,
)
from app.services.reembed import ReembedService
from app.services.repository import PostgresDocumentRepository
from app.services.storage import MinIOStorage
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(
    name="app.workers.tasks.process_document_version_task",
    bind=True,
    max_retries=3,
    default_retry_delay=5,
)
def process_document_version_task(self, version_id: str, user_id: str) -> dict:
    """Background Celery task to parse, chunk, embed, and index a document version."""
    settings = get_settings()
    configure_logging(settings.log_level)
    session_factory = get_session_factory()
    db = session_factory()
    repo = PostgresDocumentRepository(db)
    repo.set_rls_user(user_id, lock=True)
    try:
        storage = MinIOStorage(settings)
        llm = GeminiProvider(settings)
        service = IngestionService(repo=repo, storage=storage, llm=llm, settings=settings)
        service.process_version(
            user_id=user_id,
            version_id=version_id,
            mark_failed_on_error=False,
        )
        return {"status": "ready", "version_id": version_id}
    except (ValidationAppError, NotFoundError) as exc:
        logger.warning("Permanent ingestion failure for version_id=%s: %s", version_id, exc)
        repo.update_version_status(
            user_id=user_id,
            version_id=version_id,
            status="failed",
            processing_stage="failed",
            error_message=str(exc),
        )
        return {"status": "failed", "version_id": version_id, "error": str(exc)}
    except ExternalServiceError as exc:
        rate_limited = is_per_minute_rate_limit_error(exc)
        try:
            task_429_max_retries = max(
                self.max_retries,
                int(os.getenv("GEMINI_EMBED_TASK_429_MAX_RETRIES", "10")),
            )
        except ValueError:
            task_429_max_retries = max(self.max_retries, 10)
        allowed_retries = task_429_max_retries if rate_limited else self.max_retries
        logger.warning(
            "Transient service error for version_id=%s (attempt %s/%s, rate_limited=%s): %s",
            version_id,
            self.request.retries + 1,
            allowed_retries + 1,
            rate_limited,
            exc,
        )
        if self.request.retries < allowed_retries:
            repo.update_version_status(
                user_id=user_id,
                version_id=version_id,
                status="processing",
                processing_stage=f"retrying_{self.request.retries + 1}",
                error_message=str(exc),
            )
            if rate_limited:
                parsed_delay = parse_retry_delay_seconds(exc)
                countdown = max(60, min(180, int(math.ceil((parsed_delay or 60.0) + 1.0))))
                raise self.retry(exc=exc, countdown=countdown, max_retries=allowed_retries)
            countdown = min(60, 5 * (2**self.request.retries))
            raise self.retry(exc=exc, countdown=countdown)
        repo.update_version_status(
            user_id=user_id,
            version_id=version_id,
            status="failed",
            processing_stage="failed",
            error_message=str(exc),
        )
        return {"status": "failed", "version_id": version_id, "error": str(exc)}
    except Exception as exc:
        logger.exception("Task failed for version_id=%s: %s", version_id, exc)
        repo.update_version_status(
            user_id=user_id,
            version_id=version_id,
            status="failed",
            processing_stage="failed",
            error_message=str(exc),
        )
        return {"status": "failed", "version_id": version_id, "error": str(exc)}
    finally:
        db.close()


@celery_app.task(
    name="app.workers.tasks.reembed_stale_versions_task",
    bind=True,
    max_retries=3,
    default_retry_delay=10,
)
def reembed_stale_versions_task(self) -> dict:
    """Idempotent background task to re-embed versions whose model/dim differs from config."""
    settings = get_settings()
    configure_logging(settings.log_level)
    session_factory = get_session_factory()
    db = session_factory()
    try:
        repo = PostgresDocumentRepository(db)
        embedder = GeminiEmbeddingProvider(settings)
        storage = MinIOStorage(settings)
        llm = GeminiProvider(settings)
        summary = ReembedService(
            repo=repo,
            embedder=embedder,
            storage=storage,
            llm=llm,
            settings=settings,
        ).run()
        return {
            "target_model": summary.target_model,
            "target_dim": summary.target_dim,
            "stale_versions_found": summary.stale_versions_found,
            "reembedded_versions": summary.reembedded_versions,
            "reembedded_chunks": summary.reembedded_chunks,
            "failed_versions": summary.failed_versions,
        }
    finally:
        db.close()
