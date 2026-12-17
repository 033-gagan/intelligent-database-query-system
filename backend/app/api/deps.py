from abc import ABC, abstractmethod
from functools import lru_cache

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.exceptions import UnauthorizedError
from app.core.rate_limit import RateLimiter, RedisRateLimiter
from app.core.security import (
    RedisTokenRevocationStore,
    TokenRevocationStore,
    decode_access_token,
)
from app.db.models import User
from app.db.session import get_db
from app.logging_config import user_id_ctx
from app.services.llm_provider import (
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    GeminiProvider,
    LLMProvider,
)
from app.services.qa_engine import (
    QuestionCancellationStore,
    RedisQuestionCancellationStore,
)
from app.services.repository import DocumentRepository, PostgresDocumentRepository
from app.services.storage import MinIOStorage, StorageBackend

bearer_scheme = HTTPBearer(auto_error=False)


class TaskDispatcher(ABC):
    """Abstraction over Celery async task dispatch for testability."""

    @abstractmethod
    def enqueue_document_processing(self, version_id: str, user_id: str) -> None:
        ...


class CeleryTaskDispatcher(TaskDispatcher):
    """Production Celery/Redis task dispatcher."""

    def enqueue_document_processing(self, version_id: str, user_id: str) -> None:
        from app.workers.tasks import process_document_version_task

        process_document_version_task.delay(version_id=version_id, user_id=user_id)


@lru_cache
def get_storage() -> StorageBackend:
    return MinIOStorage(get_settings())


@lru_cache
def get_rate_limiter() -> RateLimiter:
    return RedisRateLimiter(get_settings().redis_url)


@lru_cache
def get_token_revocation_store() -> TokenRevocationStore:
    return RedisTokenRevocationStore(get_settings().redis_url)


@lru_cache
def get_question_cancel_store() -> QuestionCancellationStore:
    return RedisQuestionCancellationStore(get_settings().redis_url)


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


def get_llm_provider() -> LLMProvider:
    return GeminiProvider(get_settings())


def get_embedding_provider() -> EmbeddingProvider:
    return GeminiEmbeddingProvider(get_settings())


def get_task_dispatcher() -> TaskDispatcher:
    return CeleryTaskDispatcher()


def get_repository(db: Session = Depends(get_db)) -> DocumentRepository:
    return PostgresDocumentRepository(db)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    repo: DocumentRepository = Depends(get_repository),
    revocation_store: TokenRevocationStore = Depends(get_token_revocation_store),
    settings: Settings = Depends(get_settings),
) -> User:
    if not credentials or not credentials.credentials:
        raise UnauthorizedError("Authorization header with Bearer token is required.")

    try:
        payload = decode_access_token(credentials.credentials, settings=settings)
        user_id = payload.get("sub")
        if not user_id:
            raise UnauthorizedError("Invalid token subject.")
        jti = payload.get("jti")
        if jti and revocation_store.is_revoked(str(jti)):
            raise UnauthorizedError("Token has been revoked.")
    except jwt.PyJWTError as exc:
        raise UnauthorizedError(f"Invalid or expired token: {exc}") from exc

    user = repo.get_user_by_id(str(user_id))
    if not user:
        raise UnauthorizedError("Authenticated user no longer exists.")

    user_id_ctx.set(user.id)
    repo.set_rls_user(user.id, lock=True)
    return user
