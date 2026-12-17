from dataclasses import dataclass
import logging

from app.config import Settings, get_settings, validate_model_settings
from app.services.ingestion import IngestionService
from app.services.llm_provider import EmbeddingProvider, LLMProvider
from app.services.repository import DocumentRepository
from app.services.storage import StorageBackend

logger = logging.getLogger(__name__)


@dataclass
class ReembedSummary:
    target_model: str
    target_dim: int
    stale_versions_found: int
    reembedded_versions: int
    reembedded_chunks: int
    failed_versions: int


def _format_chunk_for_embedding(filename: str, section_title: str | None, content: str, footnotes_text: str | None) -> str:
    return "\n".join(
        filter(
            None,
            [
                f"Document: {filename}",
                f"Section: {section_title}" if section_title else None,
                content,
                f"Footnotes: {footnotes_text}" if footnotes_text else None,
            ],
        )
    )


class ReembedService:
    """Idempotent job to re-embed active document versions matching current model & dimension."""

    def __init__(
        self,
        repo: DocumentRepository,
        embedder: EmbeddingProvider,
        storage: StorageBackend | None = None,
        llm: LLMProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.repo = repo
        self.embedder = embedder
        self.storage = storage
        self.llm = llm
        self.cfg = settings or get_settings()

    def run(self) -> ReembedSummary:
        validate_model_settings(self.cfg)
        target_model = self.cfg.gemini_embedding_model
        target_dim = self.cfg.embedding_dim

        stale_versions = self.repo.list_versions_needing_reembed(
            target_model=target_model,
            target_dim=target_dim,
        )
        reembedded_versions = 0
        reembedded_chunks = 0
        failed_versions = 0

        for ver in stale_versions:
            self.repo.set_rls_user(ver.user_id)
            try:
                chunks = self.repo.get_version_chunks(ver.id)
                if not chunks:
                    if self.storage is not None and self.llm is not None:
                        IngestionService(
                            repo=self.repo,
                            storage=self.storage,
                            llm=self.llm,
                            settings=self.cfg,
                            embedder=self.embedder,
                        ).process_version(user_id=ver.user_id, version_id=ver.id)
                        updated_chunks = self.repo.get_version_chunks(ver.id)
                        reembedded_versions += 1
                        reembedded_chunks += len(updated_chunks)
                    else:
                        logger.warning(
                            "Skipping version_id=%s with 0 chunks because storage/llm fallback is not configured.",
                            ver.id,
                        )
                    continue

                texts = [
                    _format_chunk_for_embedding(
                        ver.filename, ch.section_title, ch.content, ch.footnotes_text
                    )
                    for ch in chunks
                ]
                vectors = self.embedder.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
                self.repo.update_version_embeddings(
                    version_id=ver.id,
                    embeddings=vectors,
                    embedding_model=target_model,
                    embedding_dim=target_dim,
                )
                reembedded_versions += 1
                reembedded_chunks += len(chunks)
                logger.info(
                    "Re-embedded version_id=%s (%d chunks) with model=%s dim=%d",
                    ver.id,
                    len(chunks),
                    target_model,
                    target_dim,
                )
            except Exception as exc:
                failed_versions += 1
                logger.exception("Failed re-embedding version_id=%s: %s", ver.id, exc)
            finally:
                self.repo.set_rls_user(None)

        return ReembedSummary(
            target_model=target_model,
            target_dim=target_dim,
            stale_versions_found=len(stale_versions),
            reembedded_versions=reembedded_versions,
            reembedded_chunks=reembedded_chunks,
            failed_versions=failed_versions,
        )


def run_cli() -> ReembedSummary:
    from app.db.session import get_session_factory
    from app.logging_config import configure_logging
    from app.services.llm_provider import GeminiEmbeddingProvider, GeminiProvider
    from app.services.repository import PostgresDocumentRepository
    from app.services.storage import MinIOStorage

    settings = get_settings()
    configure_logging(settings.log_level)
    validate_model_settings(settings)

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
        logger.info("Re-embed summary: %s", summary)
        return summary
    finally:
        db.close()


if __name__ == "__main__":
    result = run_cli()
    print(result)
