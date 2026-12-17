import logging

from app.config import Settings, get_settings
from app.core.exceptions import ValidationAppError
from app.services.chunker import StructureAwareChunker
from app.services.llm_provider import EmbeddingProvider, LLMProvider
from app.services.pdf_parser import PDFParser
from app.services.repository import DocumentRepository
from app.services.storage import StorageBackend

logger = logging.getLogger(__name__)


class IngestionService:
    """Processes a single document version incrementally without reprocessing others."""

    def __init__(
        self,
        repo: DocumentRepository,
        storage: StorageBackend,
        llm: LLMProvider,
        settings: Settings | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.repo = repo
        self.storage = storage
        self.llm = llm
        self.embedder: EmbeddingProvider = embedder or llm
        self.cfg = settings or get_settings()
        self.parser = PDFParser(max_pages=self.cfg.max_pdf_pages)
        self.chunker = StructureAwareChunker(
            max_chunk_chars=self.cfg.max_chunk_chars,
            chunk_overlap_chars=self.cfg.chunk_overlap_chars,
        )

    def process_version(
        self,
        user_id: str,
        version_id: str,
        mark_failed_on_error: bool = True,
    ) -> None:
        version = self.repo.get_version(user_id=user_id, version_id=version_id)
        try:
            self.repo.update_version_status(
                user_id=user_id,
                version_id=version_id,
                status="processing",
                processing_stage="downloading",
            )
            pdf_bytes = self.storage.get_bytes(version.storage_key)

            self.repo.update_version_status(
                user_id=user_id,
                version_id=version_id,
                status="processing",
                processing_stage="parsing_pdf",
            )
            vision_cb = (
                self.llm.extract_scanned_page if self.cfg.enable_gemini_vision_fallback else None
            )
            pages = self.parser.parse_bytes(
                pdf_bytes,
                vision_fallback=vision_cb,
            )

            self.repo.update_version_status(
                user_id=user_id,
                version_id=version_id,
                status="processing",
                processing_stage="chunking",
                page_count=len(pages),
            )
            chunks = self.chunker.chunk_pages(pages)
            if not chunks:
                raise ValidationAppError("No extractable text or tables found in PDF document.")

            self.repo.update_version_status(
                user_id=user_id,
                version_id=version_id,
                status="processing",
                processing_stage="embedding",
                page_count=len(pages),
            )
            texts_to_embed = [
                "\n".join(
                    filter(
                        None,
                        [
                            f"Document: {version.filename}",
                            f"Section: {c.section_title}" if c.section_title else None,
                            c.content,
                            f"Footnotes: {c.footnotes_text}" if c.footnotes_text else None,
                        ],
                    )
                )
                for c in chunks
            ]
            embeddings = self.embedder.embed_texts(texts_to_embed, task_type="RETRIEVAL_DOCUMENT")

            self.repo.update_version_status(
                user_id=user_id,
                version_id=version_id,
                status="processing",
                processing_stage="indexing",
                page_count=len(pages),
            )
            self.repo.activate_version_chunks(
                user_id=user_id,
                document_id=version.document_id,
                version_id=version.id,
                document_name=version.filename,
                version_number=version.version_number,
                page_count=len(pages),
                chunks=chunks,
                embeddings=embeddings,
                embedding_model=self.cfg.gemini_embedding_model,
                embedding_dim=self.cfg.embedding_dim,
            )
            logger.info(
                "Indexed document_id=%s version=%s (%d pages, %d chunks)",
                version.document_id,
                version.version_number,
                len(pages),
                len(chunks),
            )
        except Exception as exc:
            logger.exception("Document ingestion failed for version_id=%s", version_id)
            if mark_failed_on_error:
                self.repo.update_version_status(
                    user_id=user_id,
                    version_id=version_id,
                    status="failed",
                    processing_stage="failed",
                    error_message=str(exc),
                )
            raise
