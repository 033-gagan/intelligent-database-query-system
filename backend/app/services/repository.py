from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import re
import uuid
from typing import Any

import numpy as np
from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.config import get_settings
from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import (
    Conversation,
    Document,
    DocumentChunk,
    DocumentVersion,
    Message,
    User,
)
from app.db.session import set_session_rls_user
from app.services.chunker import ChunkDraft

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_version_id: str
    document_name: str
    version_number: int
    page_number: int
    chunk_index: int
    chunk_type: str
    section_title: str | None
    content: str
    table_json: dict | None
    footnotes_text: str | None
    score: float


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "had", "has", "have", "how", "in", "is", "it", "its",
        "may", "of", "on", "or", "that", "the", "their", "them", "these", "this",
        "those", "to", "was", "were", "what", "when", "where", "which", "who",
        "why", "will", "with",
    }
)


def _extract_search_terms(query_text: str, max_terms: int = 16) -> list[str]:
    """Extract safe, deduplicated search tokens with stopword filtering."""
    raw_tokens = re.findall(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*", query_text)
    filtered: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        filtered.append(tok)
    if not filtered:
        for tok in raw_tokens:
            low = tok.lower()
            if low not in seen:
                seen.add(low)
                filtered.append(tok)
    return filtered[:max_terms]


def _rrf_fuse(
    dense_ids: list[str],
    sparse_ids: list[str],
    k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for rank, cid in enumerate(dense_ids, start=1):
        scores[cid] += dense_weight * (1.0 / (k + rank))
    for rank, cid in enumerate(sparse_ids, start=1):
        scores[cid] += sparse_weight * (1.0 / (k + rank))
    return dict(scores)


def _select_with_diversity(
    scored_chunks: list[RetrievedChunk],
    top_k: int,
    max_per_doc: int = 4,
) -> list[RetrievedChunk]:
    """Select top_k chunks while avoiding single-document starvation in multi-doc queries."""
    if len(scored_chunks) <= top_k:
        return scored_chunks

    selected: list[RetrievedChunk] = []
    deferred: list[RetrievedChunk] = []
    per_doc_counts: dict[str, int] = defaultdict(int)

    for chunk in scored_chunks:
        if per_doc_counts[chunk.document_id] < max_per_doc:
            selected.append(chunk)
            per_doc_counts[chunk.document_id] += 1
            if len(selected) >= top_k:
                break
        else:
            deferred.append(chunk)

    for chunk in deferred:
        if len(selected) >= top_k:
            break
        selected.append(chunk)
    return selected


class DocumentRepository(ABC):
    """Repository abstraction over PostgreSQL+pgvector+FTS (and in-memory test double)."""

    @abstractmethod
    def create_user(self, email: str, full_name: str, password_hash: str) -> User:
        ...

    @abstractmethod
    def get_user_by_email(self, email: str) -> User | None:
        ...

    @abstractmethod
    def get_user_by_id(self, user_id: str) -> User | None:
        ...

    @abstractmethod
    def create_document_with_version(
        self,
        user_id: str,
        title: str,
        filename: str,
        storage_key: str,
        file_size_bytes: int,
        sha256: str,
    ) -> tuple[Document, DocumentVersion]:
        ...

    @abstractmethod
    def add_document_version(
        self,
        user_id: str,
        document_id: str,
        filename: str,
        storage_key: str,
        file_size_bytes: int,
        sha256: str,
    ) -> tuple[Document, DocumentVersion]:
        ...

    @abstractmethod
    def list_documents(self, user_id: str) -> list[Document]:
        ...

    @abstractmethod
    def get_document(self, user_id: str, document_id: str) -> Document:
        ...

    @abstractmethod
    def get_version(self, user_id: str, version_id: str) -> DocumentVersion:
        ...

    @abstractmethod
    def update_version_status(
        self,
        user_id: str,
        version_id: str,
        status: str,
        processing_stage: str,
        page_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        ...

    @abstractmethod
    def update_version_storage_key(self, user_id: str, version_id: str, storage_key: str) -> None:
        ...

    @abstractmethod
    def activate_version_chunks(
        self,
        user_id: str,
        document_id: str,
        version_id: str,
        document_name: str,
        version_number: int,
        page_count: int,
        chunks: list[ChunkDraft],
        embeddings: list[list[float]],
        embedding_model: str = "gemini-embedding-001",
        embedding_dim: int = 1536,
    ) -> None:
        ...

    @abstractmethod
    def list_versions_needing_reembed(
        self, target_model: str, target_dim: int
    ) -> list[DocumentVersion]:
        ...

    @abstractmethod
    def get_version_chunks(self, version_id: str) -> list[DocumentChunk]:
        ...

    @abstractmethod
    def update_version_embeddings(
        self,
        version_id: str,
        embeddings: list[list[float]],
        embedding_model: str,
        embedding_dim: int,
    ) -> None:
        ...

    @abstractmethod
    def delete_document(self, user_id: str, document_id: str) -> list[str]:
        """Delete document & return deleted storage keys."""

    @abstractmethod
    def hybrid_search(
        self,
        user_id: str,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 10,
        dense_candidates: int = 25,
        sparse_candidates: int = 25,
        document_ids: list[str] | None = None,
        embedding_model: str | None = None,
        embedding_dim: int | None = None,
    ) -> list[RetrievedChunk]:
        ...

    @abstractmethod
    def create_conversation(self, user_id: str, title: str = "New Conversation") -> Conversation:
        ...

    @abstractmethod
    def list_conversations(self, user_id: str) -> list[Conversation]:
        ...

    @abstractmethod
    def get_conversation(self, user_id: str, conversation_id: str) -> Conversation:
        ...

    @abstractmethod
    def delete_conversation(self, user_id: str, conversation_id: str) -> None:
        ...

    def set_rls_user(self, user_id: str | None, *, lock: bool = False) -> None:
        """Bind or clear per-transaction database RLS user context when supported."""
        return None

    @abstractmethod
    def add_message(
        self,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        structured_response: dict | None = None,
        new_title: str | None = None,
    ) -> Message:
        ...


class PostgresDocumentRepository(DocumentRepository):
    """Production PostgreSQL + pgvector + FTS repository with strict user_id + RLS isolation."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def set_rls_user(self, user_id: str | None, *, lock: bool = False) -> None:
        set_session_rls_user(self.db, user_id, lock=lock)

    def create_user(self, email: str, full_name: str, password_hash: str) -> User:
        normalized = email.strip().lower()
        existing = self.get_user_by_email(normalized)
        if existing:
            raise ConflictError("An account with this email already exists.")
        user = User(email=normalized, full_name=full_name.strip(), password_hash=password_hash)
        self.db.add(user)
        try:
            self.db.commit()
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError("An account with this email already exists.") from exc
        self.db.refresh(user)
        return user

    def get_user_by_email(self, email: str) -> User | None:
        return self.db.scalar(select(User).where(User.email == email.strip().lower()))

    def get_user_by_id(self, user_id: str) -> User | None:
        return self.db.scalar(select(User).where(User.id == user_id))

    def create_document_with_version(
        self,
        user_id: str,
        title: str,
        filename: str,
        storage_key: str,
        file_size_bytes: int,
        sha256: str,
    ) -> tuple[Document, DocumentVersion]:
        self.set_rls_user(user_id)
        doc_id = str(uuid.uuid4())
        ver_id = str(uuid.uuid4())
        doc = Document(
            id=doc_id,
            user_id=user_id,
            title=title,
            original_filename=filename,
            current_version_number=1,
        )
        version = DocumentVersion(
            id=ver_id,
            document_id=doc_id,
            user_id=user_id,
            version_number=1,
            filename=filename,
            storage_key=storage_key,
            file_size_bytes=file_size_bytes,
            sha256=sha256,
            status="pending",
            processing_stage="queued",
            is_current=True,
        )
        self.db.add(doc)
        self.db.add(version)
        self.db.commit()
        self.db.refresh(doc)
        self.db.refresh(version)
        return doc, version

    def add_document_version(
        self,
        user_id: str,
        document_id: str,
        filename: str,
        storage_key: str,
        file_size_bytes: int,
        sha256: str,
    ) -> tuple[Document, DocumentVersion]:
        self.set_rls_user(user_id)
        locked_doc = self.db.scalar(
            select(Document)
            .where(Document.id == document_id, Document.user_id == user_id)
            .with_for_update()
        )
        if not locked_doc:
            raise NotFoundError("Document not found.")
        max_ver = self.db.scalar(
            select(func.max(DocumentVersion.version_number)).where(
                DocumentVersion.document_id == document_id,
                DocumentVersion.user_id == user_id,
            )
        )
        next_ver = (max_ver or 0) + 1
        version = DocumentVersion(
            id=str(uuid.uuid4()),
            document_id=locked_doc.id,
            user_id=user_id,
            version_number=next_ver,
            filename=filename,
            storage_key=storage_key,
            file_size_bytes=file_size_bytes,
            sha256=sha256,
            status="pending",
            processing_stage="queued",
            is_current=False,
        )
        self.db.add(version)
        try:
            self.db.commit()
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError("Concurrent version upload conflicted; please retry.") from exc
        self.db.refresh(version)
        doc = self.get_document(user_id, document_id)
        return doc, version

    def list_documents(self, user_id: str) -> list[Document]:
        self.set_rls_user(user_id)
        stmt = (
            select(Document)
            .where(Document.user_id == user_id)
            .options(selectinload(Document.versions))
            .order_by(Document.updated_at.desc())
        )
        return list(self.db.scalars(stmt).all())

    def get_document(self, user_id: str, document_id: str) -> Document:
        self.set_rls_user(user_id)
        stmt = (
            select(Document)
            .where(Document.id == document_id, Document.user_id == user_id)
            .options(selectinload(Document.versions))
        )
        doc = self.db.scalar(stmt)
        if not doc:
            raise NotFoundError("Document not found.")
        return doc

    def get_version(self, user_id: str, version_id: str) -> DocumentVersion:
        self.set_rls_user(user_id)
        stmt = select(DocumentVersion).where(
            DocumentVersion.id == version_id,
            DocumentVersion.user_id == user_id,
        )
        ver = self.db.scalar(stmt)
        if not ver:
            raise NotFoundError("Document version not found.")
        return ver

    def update_version_status(
        self,
        user_id: str,
        version_id: str,
        status: str,
        processing_stage: str,
        page_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        self.set_rls_user(user_id)
        values: dict[str, Any] = {
            "status": status,
            "processing_stage": processing_stage,
            "error_message": error_message,
        }
        if page_count is not None:
            values["page_count"] = page_count
        if status in {"ready", "failed"}:
            values["completed_at"] = _utcnow()
        self.db.execute(
            update(DocumentVersion)
            .where(DocumentVersion.id == version_id, DocumentVersion.user_id == user_id)
            .values(**values)
        )
        self.db.commit()

    def update_version_storage_key(self, user_id: str, version_id: str, storage_key: str) -> None:
        self.set_rls_user(user_id)
        self.db.execute(
            update(DocumentVersion)
            .where(DocumentVersion.id == version_id, DocumentVersion.user_id == user_id)
            .values(storage_key=storage_key)
        )
        self.db.commit()

    def activate_version_chunks(
        self,
        user_id: str,
        document_id: str,
        version_id: str,
        document_name: str,
        version_number: int,
        page_count: int,
        chunks: list[ChunkDraft],
        embeddings: list[list[float]],
        embedding_model: str = "gemini-embedding-001",
        embedding_dim: int = 1536,
    ) -> None:
        self.set_rls_user(user_id)
        # Atomic swap: deactivate older version chunks, insert new active chunks, mark current version.
        self.db.execute(
            update(DocumentChunk)
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.user_id == user_id,
                DocumentChunk.is_active.is_(True),
            )
            .values(is_active=False)
        )
        self.db.execute(
            update(DocumentVersion)
            .where(
                DocumentVersion.document_id == document_id,
                DocumentVersion.user_id == user_id,
            )
            .values(is_current=False)
        )

        chunk_models = [
            DocumentChunk(
                id=str(uuid.uuid4()),
                document_id=document_id,
                document_version_id=version_id,
                user_id=user_id,
                document_name=document_name,
                version_number=version_number,
                page_number=draft.page_number,
                chunk_index=draft.chunk_index,
                chunk_type=draft.chunk_type,
                section_title=draft.section_title,
                content=draft.content,
                table_json=draft.table_json,
                footnotes_text=draft.footnotes_text,
                is_active=True,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                embedding=emb,
            )
            for draft, emb in zip(chunks, embeddings, strict=True)
        ]
        self.db.add_all(chunk_models)

        self.db.execute(
            update(DocumentVersion)
            .where(DocumentVersion.id == version_id, DocumentVersion.user_id == user_id)
            .values(
                status="ready",
                processing_stage="completed",
                page_count=page_count,
                chunk_count=len(chunk_models),
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                error_message=None,
                is_current=True,
                completed_at=_utcnow(),
            )
        )
        self.db.execute(
            update(Document)
            .where(Document.id == document_id, Document.user_id == user_id)
            .values(
                current_version_number=version_number,
                updated_at=_utcnow(),
            )
        )
        self.db.commit()

    def list_versions_needing_reembed(
        self, target_model: str, target_dim: int
    ) -> list[DocumentVersion]:
        bind = self.db.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            targets = self.db.execute(
                text(
                    "SELECT version_id, user_id "
                    "FROM klarixa_list_stale_reembed_targets(:target_model, :target_dim)"
                ),
                {"target_model": target_model, "target_dim": target_dim},
            ).all()
            versions: list[DocumentVersion] = []
            try:
                for ver_id, owner_user_id in targets:
                    self.set_rls_user(owner_user_id)
                    ver = self.db.scalar(
                        select(DocumentVersion).where(DocumentVersion.id == ver_id)
                    )
                    if ver is not None:
                        versions.append(ver)
            finally:
                self.set_rls_user(None)
            return versions

        mismatch_chunks_subq = (
            select(DocumentChunk.id)
            .where(
                DocumentChunk.document_version_id == DocumentVersion.id,
                or_(
                    DocumentChunk.embedding.is_(None),
                    DocumentChunk.embedding_model.is_(None),
                    DocumentChunk.embedding_model != target_model,
                    DocumentChunk.embedding_dim.is_(None),
                    DocumentChunk.embedding_dim != target_dim,
                    DocumentChunk.is_active.is_(False),
                ),
            )
            .exists()
        )
        stmt = (
            select(DocumentVersion)
            .where(
                DocumentVersion.is_current.is_(True),
                or_(
                    DocumentVersion.status == "ready",
                    mismatch_chunks_subq,
                ),
                or_(
                    DocumentVersion.embedding_model.is_(None),
                    DocumentVersion.embedding_model != target_model,
                    DocumentVersion.embedding_dim.is_(None),
                    DocumentVersion.embedding_dim != target_dim,
                    mismatch_chunks_subq,
                ),
            )
            .order_by(DocumentVersion.created_at.asc())
        )
        return list(self.db.scalars(stmt).all())

    def get_version_chunks(self, version_id: str) -> list[DocumentChunk]:
        stmt = (
            select(DocumentChunk)
            .where(DocumentChunk.document_version_id == version_id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
        return list(self.db.scalars(stmt).all())

    def update_version_embeddings(
        self,
        version_id: str,
        embeddings: list[list[float]],
        embedding_model: str,
        embedding_dim: int,
    ) -> None:
        ver = self.db.scalar(select(DocumentVersion).where(DocumentVersion.id == version_id))
        if not ver:
            raise NotFoundError("Document version not found.")
        chunks = self.get_version_chunks(version_id)
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Embedding count mismatch for version {version_id}: {len(embeddings)} != {len(chunks)}"
            )

        # Deactivate chunks from older versions of this document before activating re-embedded chunks.
        self.db.execute(
            update(DocumentChunk)
            .where(
                DocumentChunk.document_id == ver.document_id,
                DocumentChunk.document_version_id != version_id,
                DocumentChunk.is_active.is_(True),
            )
            .values(is_active=False)
        )
        for chunk, emb in zip(chunks, embeddings, strict=True):
            chunk.embedding = emb
            chunk.embedding_model = embedding_model
            chunk.embedding_dim = embedding_dim
            chunk.is_active = True

        ver.embedding_model = embedding_model
        ver.embedding_dim = embedding_dim
        ver.status = "ready"
        ver.processing_stage = "completed"
        ver.chunk_count = len(chunks)
        ver.is_current = True
        self.db.commit()

    def delete_document(self, user_id: str, document_id: str) -> list[str]:
        self.set_rls_user(user_id)
        doc = self.get_document(user_id, document_id)
        storage_keys = [v.storage_key for v in doc.versions]
        self.db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.user_id == user_id,
            )
        )
        self.db.delete(doc)
        self.db.commit()
        return storage_keys

    def hybrid_search(
        self,
        user_id: str,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 10,
        dense_candidates: int = 25,
        sparse_candidates: int = 25,
        document_ids: list[str] | None = None,
        embedding_model: str | None = None,
        embedding_dim: int | None = None,
    ) -> list[RetrievedChunk]:
        self.set_rls_user(user_id)
        if document_ids is not None and len(document_ids) == 0:
            return []

        cfg = get_settings()
        target_model = embedding_model or cfg.gemini_embedding_model
        target_dim = embedding_dim or cfg.embedding_dim

        # Never mix old and new vectors in search: restrict to matching embedding model & dimension.
        base_filters = [
            DocumentChunk.user_id == user_id,
            DocumentChunk.is_active.is_(True),
            DocumentChunk.embedding.is_not(None),
            DocumentChunk.embedding_model == target_model,
            DocumentChunk.embedding_dim == target_dim,
        ]
        if document_ids:
            base_filters.append(DocumentChunk.document_id.in_(document_ids))

        # 1. Dense pgvector cosine search (with iterative scan for selective tenant filters)
        try:
            with self.db.begin_nested():
                self.db.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        except SQLAlchemyError:
            try:
                with self.db.begin_nested():
                    self.db.execute(text("SET LOCAL hnsw.ef_search = 200"))
            except SQLAlchemyError:
                pass
        distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding)
        dense_stmt = (
            select(DocumentChunk)
            .where(*base_filters)
            .order_by(distance_expr.asc())
            .limit(dense_candidates)
        )
        dense_rows = list(self.db.scalars(dense_stmt).all())

        # 2. Sparse PostgreSQL Full-Text Search (ts_rank_cd)
        cleaned_terms = _extract_search_terms(query_text, max_terms=16)
        sparse_rows: list[DocumentChunk] = []
        if cleaned_terms:
            or_query = " OR ".join(cleaned_terms)
            ts_query = func.websearch_to_tsquery("english", or_query)
            rank_expr = func.ts_rank_cd(DocumentChunk.search_vector, ts_query)
            sparse_stmt = (
                select(DocumentChunk)
                .where(*base_filters, DocumentChunk.search_vector.op("@@")(ts_query))
                .order_by(rank_expr.desc())
                .limit(sparse_candidates)
            )
            sparse_rows = list(self.db.scalars(sparse_stmt).all())

        chunk_map: dict[str, DocumentChunk] = {c.id: c for c in dense_rows}
        for c in sparse_rows:
            chunk_map[c.id] = c
        if not chunk_map:
            return []

        rrf_scores = _rrf_fuse(
            [c.id for c in dense_rows],
            [c.id for c in sparse_rows],
        )
        ordered = sorted(
            chunk_map.values(),
            key=lambda c: rrf_scores.get(c.id, 0.0),
            reverse=True,
        )
        retrieved = [
            RetrievedChunk(
                chunk_id=c.id,
                document_id=c.document_id,
                document_version_id=c.document_version_id,
                document_name=c.document_name,
                version_number=c.version_number,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                chunk_type=c.chunk_type,
                section_title=c.section_title,
                content=c.content,
                table_json=c.table_json,
                footnotes_text=c.footnotes_text,
                score=rrf_scores.get(c.id, 0.0),
            )
            for c in ordered
        ]
        selected = _select_with_diversity(retrieved, top_k=top_k)

        # 3. Expand same-page footnotes so exceptions/conditions are always present.
        page_keys = {(c.document_version_id, c.page_number) for c in selected}
        selected_ids = {c.chunk_id for c in selected}
        for ver_id, page_num in page_keys:
            fn_rows = list(
                self.db.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.user_id == user_id,
                        DocumentChunk.is_active.is_(True),
                        DocumentChunk.embedding.is_not(None),
                        DocumentChunk.embedding_model == target_model,
                        DocumentChunk.embedding_dim == target_dim,
                        DocumentChunk.document_version_id == ver_id,
                        DocumentChunk.page_number == page_num,
                        DocumentChunk.chunk_type == "footnote",
                    )
                ).all()
            )
            for fn in fn_rows:
                if fn.id not in selected_ids:
                    selected.append(
                        RetrievedChunk(
                            chunk_id=fn.id,
                            document_id=fn.document_id,
                            document_version_id=fn.document_version_id,
                            document_name=fn.document_name,
                            version_number=fn.version_number,
                            page_number=fn.page_number,
                            chunk_index=fn.chunk_index,
                            chunk_type=fn.chunk_type,
                            section_title=fn.section_title,
                            content=fn.content,
                            table_json=fn.table_json,
                            footnotes_text=fn.footnotes_text,
                            score=0.0,
                        )
                    )
                    selected_ids.add(fn.id)
        return selected

    def create_conversation(self, user_id: str, title: str = "New Conversation") -> Conversation:
        self.set_rls_user(user_id)
        conv = Conversation(user_id=user_id, title=title)
        self.db.add(conv)
        self.db.commit()
        self.db.refresh(conv)
        return conv

    def list_conversations(self, user_id: str) -> list[Conversation]:
        self.set_rls_user(user_id)
        stmt = (
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .options(selectinload(Conversation.messages))
            .order_by(Conversation.updated_at.desc())
        )
        return list(self.db.scalars(stmt).all())

    def get_conversation(self, user_id: str, conversation_id: str) -> Conversation:
        self.set_rls_user(user_id)
        stmt = (
            select(Conversation)
            .where(Conversation.id == conversation_id, Conversation.user_id == user_id)
            .options(selectinload(Conversation.messages))
        )
        conv = self.db.scalar(stmt)
        if not conv:
            raise NotFoundError("Conversation not found.")
        return conv

    def delete_conversation(self, user_id: str, conversation_id: str) -> None:
        self.set_rls_user(user_id)
        conv = self.get_conversation(user_id, conversation_id)
        self.db.delete(conv)
        self.db.commit()

    def add_message(
        self,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        structured_response: dict | None = None,
        new_title: str | None = None,
    ) -> Message:
        self.set_rls_user(user_id)
        conv = self.get_conversation(user_id, conversation_id)
        msg = Message(
            conversation_id=conv.id,
            user_id=user_id,
            role=role,
            content=content,
            structured_response=structured_response,
        )
        self.db.add(msg)
        conv.updated_at = _utcnow()
        if new_title:
            conv.title = new_title[:255]
        self.db.commit()
        self.db.refresh(msg)
        return msg


class InMemoryDocumentRepository(DocumentRepository):
    """Thread-safe/deterministic in-memory repository for offline tests."""

    def __init__(self) -> None:
        self.users: dict[str, User] = {}
        self.documents: dict[str, Document] = {}
        self.versions: dict[str, DocumentVersion] = {}
        self.chunks: dict[str, DocumentChunk] = {}
        self.conversations: dict[str, Conversation] = {}
        self.messages: dict[str, list[Message]] = defaultdict(list)

    def create_user(self, email: str, full_name: str, password_hash: str) -> User:
        normalized = email.strip().lower()
        if self.get_user_by_email(normalized):
            raise ConflictError("An account with this email already exists.")
        user = User(
            id=str(uuid.uuid4()),
            email=normalized,
            full_name=full_name.strip(),
            password_hash=password_hash,
            created_at=_utcnow(),
        )
        self.users[user.id] = user
        return user

    def get_user_by_email(self, email: str) -> User | None:
        normalized = email.strip().lower()
        return next((u for u in self.users.values() if u.email == normalized), None)

    def get_user_by_id(self, user_id: str) -> User | None:
        return self.users.get(user_id)

    def create_document_with_version(
        self,
        user_id: str,
        title: str,
        filename: str,
        storage_key: str,
        file_size_bytes: int,
        sha256: str,
    ) -> tuple[Document, DocumentVersion]:
        now = _utcnow()
        doc_id = str(uuid.uuid4())
        ver_id = str(uuid.uuid4())
        ver = DocumentVersion(
            id=ver_id,
            document_id=doc_id,
            user_id=user_id,
            version_number=1,
            filename=filename,
            storage_key=storage_key,
            file_size_bytes=file_size_bytes,
            sha256=sha256,
            status="pending",
            processing_stage="queued",
            page_count=0,
            chunk_count=0,
            is_current=True,
            created_at=now,
        )
        doc = Document(
            id=doc_id,
            user_id=user_id,
            title=title,
            original_filename=filename,
            current_version_number=1,
            created_at=now,
            updated_at=now,
            versions=[ver],
        )
        self.documents[doc.id] = doc
        self.versions[ver.id] = ver
        return doc, ver

    def add_document_version(
        self,
        user_id: str,
        document_id: str,
        filename: str,
        storage_key: str,
        file_size_bytes: int,
        sha256: str,
    ) -> tuple[Document, DocumentVersion]:
        doc = self.get_document(user_id, document_id)
        next_ver = max((v.version_number for v in doc.versions), default=0) + 1
        ver = DocumentVersion(
            id=str(uuid.uuid4()),
            document_id=doc.id,
            user_id=user_id,
            version_number=next_ver,
            filename=filename,
            storage_key=storage_key,
            file_size_bytes=file_size_bytes,
            sha256=sha256,
            status="pending",
            processing_stage="queued",
            page_count=0,
            chunk_count=0,
            is_current=False,
            created_at=_utcnow(),
        )
        self.versions[ver.id] = ver
        doc.versions.insert(0, ver)
        return doc, ver

    def list_documents(self, user_id: str) -> list[Document]:
        docs = [d for d in self.documents.values() if d.user_id == user_id]
        docs.sort(key=lambda d: d.updated_at, reverse=True)
        for d in docs:
            d.versions.sort(key=lambda v: v.version_number, reverse=True)
        return docs

    def get_document(self, user_id: str, document_id: str) -> Document:
        doc = self.documents.get(document_id)
        if not doc or doc.user_id != user_id:
            raise NotFoundError("Document not found.")
        doc.versions.sort(key=lambda v: v.version_number, reverse=True)
        return doc

    def get_version(self, user_id: str, version_id: str) -> DocumentVersion:
        ver = self.versions.get(version_id)
        if not ver or ver.user_id != user_id:
            raise NotFoundError("Document version not found.")
        return ver

    def update_version_status(
        self,
        user_id: str,
        version_id: str,
        status: str,
        processing_stage: str,
        page_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        ver = self.get_version(user_id, version_id)
        ver.status = status
        ver.processing_stage = processing_stage
        ver.error_message = error_message
        if page_count is not None:
            ver.page_count = page_count
        if status in {"ready", "failed"}:
            ver.completed_at = _utcnow()

    def update_version_storage_key(self, user_id: str, version_id: str, storage_key: str) -> None:
        ver = self.get_version(user_id, version_id)
        ver.storage_key = storage_key

    def activate_version_chunks(
        self,
        user_id: str,
        document_id: str,
        version_id: str,
        document_name: str,
        version_number: int,
        page_count: int,
        chunks: list[ChunkDraft],
        embeddings: list[list[float]],
        embedding_model: str = "gemini-embedding-001",
        embedding_dim: int = 1536,
    ) -> None:
        doc = self.get_document(user_id, document_id)
        for ch in self.chunks.values():
            if ch.document_id == document_id and ch.user_id == user_id:
                ch.is_active = False
        for v in doc.versions:
            v.is_current = v.id == version_id

        for draft, emb in zip(chunks, embeddings, strict=True):
            cid = str(uuid.uuid4())
            self.chunks[cid] = DocumentChunk(
                id=cid,
                document_id=document_id,
                document_version_id=version_id,
                user_id=user_id,
                document_name=document_name,
                version_number=version_number,
                page_number=draft.page_number,
                chunk_index=draft.chunk_index,
                chunk_type=draft.chunk_type,
                section_title=draft.section_title,
                content=draft.content,
                table_json=draft.table_json,
                footnotes_text=draft.footnotes_text,
                is_active=True,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                embedding=emb,
                search_vector="",
                created_at=_utcnow(),
            )
        ver = self.get_version(user_id, version_id)
        ver.status = "ready"
        ver.processing_stage = "completed"
        ver.page_count = page_count
        ver.chunk_count = len(chunks)
        ver.embedding_model = embedding_model
        ver.embedding_dim = embedding_dim
        ver.error_message = None
        ver.is_current = True
        ver.completed_at = _utcnow()
        doc.current_version_number = version_number
        doc.updated_at = _utcnow()

    def list_versions_needing_reembed(
        self, target_model: str, target_dim: int
    ) -> list[DocumentVersion]:
        result: list[DocumentVersion] = []
        for ver in sorted(self.versions.values(), key=lambda v: v.created_at):
            if not ver.is_current:
                continue
            ver_chunks = [c for c in self.chunks.values() if c.document_version_id == ver.id]
            has_mismatch_chunk = any(
                c.embedding is None
                or c.embedding_model != target_model
                or c.embedding_dim != target_dim
                or not c.is_active
                for c in ver_chunks
            )
            if (
                ver.status == "ready" or has_mismatch_chunk
            ) and (
                ver.embedding_model != target_model
                or ver.embedding_dim != target_dim
                or has_mismatch_chunk
            ):
                result.append(ver)
        return result

    def get_version_chunks(self, version_id: str) -> list[DocumentChunk]:
        chunks = [c for c in self.chunks.values() if c.document_version_id == version_id]
        chunks.sort(key=lambda c: c.chunk_index)
        return chunks

    def update_version_embeddings(
        self,
        version_id: str,
        embeddings: list[list[float]],
        embedding_model: str,
        embedding_dim: int,
    ) -> None:
        ver = self.versions.get(version_id)
        if not ver:
            raise NotFoundError("Document version not found.")
        chunks = self.get_version_chunks(version_id)
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Embedding count mismatch for version {version_id}: {len(embeddings)} != {len(chunks)}"
            )
        for ch in self.chunks.values():
            if ch.document_id == ver.document_id and ch.document_version_id != version_id:
                ch.is_active = False
        for ch, emb in zip(chunks, embeddings, strict=True):
            ch.embedding = emb
            ch.embedding_model = embedding_model
            ch.embedding_dim = embedding_dim
            ch.is_active = True
        ver.embedding_model = embedding_model
        ver.embedding_dim = embedding_dim
        ver.status = "ready"
        ver.processing_stage = "completed"
        ver.chunk_count = len(chunks)
        ver.is_current = True

    def delete_document(self, user_id: str, document_id: str) -> list[str]:
        self.set_rls_user(user_id)
        doc = self.get_document(user_id, document_id)
        keys = [v.storage_key for v in doc.versions]
        for v in doc.versions:
            self.versions.pop(v.id, None)
        chunk_ids = [
            cid
            for cid, ch in self.chunks.items()
            if ch.document_id == document_id and ch.user_id == user_id
        ]
        for cid in chunk_ids:
            del self.chunks[cid]
        del self.documents[document_id]
        return keys

    def hybrid_search(
        self,
        user_id: str,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 10,
        dense_candidates: int = 25,
        sparse_candidates: int = 25,
        document_ids: list[str] | None = None,
        embedding_model: str | None = None,
        embedding_dim: int | None = None,
    ) -> list[RetrievedChunk]:
        self.set_rls_user(user_id)
        if document_ids is not None and len(document_ids) == 0:
            return []

        cfg = get_settings()
        target_model = embedding_model or cfg.gemini_embedding_model
        target_dim = embedding_dim or cfg.embedding_dim

        candidates = [
            ch
            for ch in self.chunks.values()
            if ch.user_id == user_id
            and ch.is_active
            and ch.embedding is not None
            and ch.embedding_model == target_model
            and ch.embedding_dim == target_dim
            and len(ch.embedding) == target_dim
            and (document_ids is None or ch.document_id in document_ids)
        ]
        if not candidates:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        dense_scored = []
        for ch in candidates:
            c_vec = np.asarray(ch.embedding, dtype=np.float32)
            c_norm = float(np.linalg.norm(c_vec))
            sim = float(np.dot(q_vec, c_vec) / (q_norm * c_norm)) if (q_norm > 0 and c_norm > 0) else 0.0
            dense_scored.append((sim, ch))
        dense_scored.sort(key=lambda pair: pair[0], reverse=True)
        dense_ids = [ch.id for _, ch in dense_scored[:dense_candidates]]

        terms = [t.lower() for t in _extract_search_terms(query_text, max_terms=16)]
        sparse_scored = []
        for ch in candidates:
            haystack = " ".join(
                filter(None, [ch.document_name, ch.section_title, ch.content, ch.footnotes_text])
            ).lower()
            token_counts = Counter(re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", haystack))
            hits = sum(token_counts.get(t, 0) for t in terms)
            if hits > 0:
                sparse_scored.append((hits, ch))
        sparse_scored.sort(key=lambda pair: pair[0], reverse=True)
        sparse_ids = [ch.id for _, ch in sparse_scored[:sparse_candidates]]

        rrf_scores = _rrf_fuse(dense_ids, sparse_ids)
        by_id = {ch.id: ch for ch in candidates}
        ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)

        retrieved = [
            RetrievedChunk(
                chunk_id=ch.id,
                document_id=ch.document_id,
                document_version_id=ch.document_version_id,
                document_name=ch.document_name,
                version_number=ch.version_number,
                page_number=ch.page_number,
                chunk_index=ch.chunk_index,
                chunk_type=ch.chunk_type,
                section_title=ch.section_title,
                content=ch.content,
                table_json=ch.table_json,
                footnotes_text=ch.footnotes_text,
                score=rrf_scores[cid],
            )
            for cid in ranked_ids
            if (ch := by_id.get(cid)) is not None
        ]
        selected = _select_with_diversity(retrieved, top_k=top_k)

        page_keys = {(c.document_version_id, c.page_number) for c in selected}
        selected_ids = {c.chunk_id for c in selected}
        for ch in candidates:
            if (
                ch.chunk_type == "footnote"
                and (ch.document_version_id, ch.page_number) in page_keys
                and ch.id not in selected_ids
            ):
                selected.append(
                    RetrievedChunk(
                        chunk_id=ch.id,
                        document_id=ch.document_id,
                        document_version_id=ch.document_version_id,
                        document_name=ch.document_name,
                        version_number=ch.version_number,
                        page_number=ch.page_number,
                        chunk_index=ch.chunk_index,
                        chunk_type=ch.chunk_type,
                        section_title=ch.section_title,
                        content=ch.content,
                        table_json=ch.table_json,
                        footnotes_text=ch.footnotes_text,
                        score=0.0,
                    )
                )
                selected_ids.add(ch.id)
        return selected

    def create_conversation(self, user_id: str, title: str = "New Conversation") -> Conversation:
        now = _utcnow()
        conv = Conversation(
            id=str(uuid.uuid4()),
            user_id=user_id,
            title=title,
            created_at=now,
            updated_at=now,
            messages=[],
        )
        self.conversations[conv.id] = conv
        return conv

    def list_conversations(self, user_id: str) -> list[Conversation]:
        convs = [c for c in self.conversations.values() if c.user_id == user_id]
        convs.sort(key=lambda c: c.updated_at, reverse=True)
        for c in convs:
            c.messages = list(self.messages[c.id])
        return convs

    def get_conversation(self, user_id: str, conversation_id: str) -> Conversation:
        conv = self.conversations.get(conversation_id)
        if not conv or conv.user_id != user_id:
            raise NotFoundError("Conversation not found.")
        conv.messages = list(self.messages[conv.id])
        return conv

    def delete_conversation(self, user_id: str, conversation_id: str) -> None:
        self.set_rls_user(user_id)
        conv = self.get_conversation(user_id, conversation_id)
        self.messages.pop(conv.id, None)
        del self.conversations[conv.id]

    def add_message(
        self,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        structured_response: dict | None = None,
        new_title: str | None = None,
    ) -> Message:
        self.set_rls_user(user_id)
        conv = self.get_conversation(user_id, conversation_id)
        msg = Message(
            id=str(uuid.uuid4()),
            conversation_id=conv.id,
            user_id=user_id,
            role=role,
            content=content,
            structured_response=structured_response,
            created_at=_utcnow(),
        )
        self.messages[conv.id].append(msg)
        conv.messages = list(self.messages[conv.id])
        conv.updated_at = _utcnow()
        if new_title:
            conv.title = new_title[:255]
        return msg
