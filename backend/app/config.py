from functools import lru_cache
import re
from pydantic_settings import BaseSettings, SettingsConfigDict

_GEN_MODEL_RE = re.compile(r"^(?:models/)?gemini-[a-z0-9][a-z0-9._-]*$", re.IGNORECASE)
_EMBED_MODEL_RE = re.compile(
    r"^(?:models/)?(?:gemini-embedding|text-embedding)-[a-z0-9._-]+$", re.IGNORECASE
)
_PLACEHOLDER_PREFIXES = ("your-", "change-me", "replace-with", "<")


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Klarixa Intelligent Document Query System"
    environment: str = "development"
    log_level: str = "INFO"

    # Security & JWT
    jwt_secret_key: str = "change-me-in-production-use-a-long-random-secret"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440

    # PostgreSQL + pgvector
    database_url: str = "postgresql+psycopg://klarixa:klarixa@localhost:5432/klarixa_docs"
    app_database_url: str | None = None

    @property
    def runtime_database_url(self) -> str:
        """Database URL used by API and worker (non-owner role without BYPASSRLS when configured)."""
        return (self.app_database_url or "").strip() or self.database_url

    # Redis & Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"
    celery_task_always_eager: bool = False

    # MinIO Object Storage
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "klarixa-documents"
    minio_secure: bool = False

    # Google Gemini API
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 1536
    enable_gemini_vision_fallback: bool = True
    gemini_timeout_seconds: float = 30.0
    gemini_embed_batch_size: int = 50
    gemini_max_retries: int = 3
    gemini_retry_base_seconds: float = 1.0

    # Chunking & Retrieval
    max_chunk_chars: int = 1600
    chunk_overlap_chars: int = 200
    retrieval_top_k: int = 10
    retrieval_dense_candidates: int = 25
    retrieval_sparse_candidates: int = 25
    max_upload_size_mb: int = 50
    max_pdf_pages: int = 200
    max_history_turns: int = 6

    # Celery limits & rate limiting
    celery_soft_time_limit: int = 240
    celery_time_limit: int = 300
    rate_limit_enabled: bool = True
    auth_rate_limit_per_minute: int = 20
    upload_rate_limit_per_minute: int = 30
    ask_rate_limit_per_minute: int = 60

    # CORS
    cors_origins: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173"


def validate_model_settings(settings: Settings) -> None:
    """Validate LLM and embedding model settings at startup; fail fast with clear errors."""
    llm_model = (settings.gemini_model or "").strip()
    if (
        not llm_model
        or llm_model.lower().startswith(_PLACEHOLDER_PREFIXES)
        or not _GEN_MODEL_RE.match(llm_model)
        or "embedding" in llm_model.lower()
    ):
        raise RuntimeError(
            f"Invalid GEMINI_MODEL '{settings.gemini_model}': set GEMINI_MODEL in environment "
            "to a valid Gemini generative model (e.g. 'gemini-3.8-flash')."
        )

    embed_model = (settings.gemini_embedding_model or "").strip()
    if (
        not embed_model
        or embed_model.lower().startswith(_PLACEHOLDER_PREFIXES)
        or not _EMBED_MODEL_RE.match(embed_model)
    ):
        raise RuntimeError(
            f"Invalid GEMINI_EMBEDDING_MODEL '{settings.gemini_embedding_model}': set "
            "GEMINI_EMBEDDING_MODEL in environment to a valid embedding model (e.g. 'gemini-embedding-001')."
        )

    if settings.embedding_dim <= 0 or settings.embedding_dim > 3072:
        raise RuntimeError(
            f"Invalid EMBEDDING_DIM '{settings.embedding_dim}': must be between 1 and 3072 "
            "(1536 recommended for gemini-embedding-001)."
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
