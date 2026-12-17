from abc import ABC, abstractmethod
from dataclasses import asdict
import inspect
import logging
import threading
import time
from typing import Callable

from app.config import Settings, get_settings
from app.core.exceptions import NotFoundError, QuestionCancelledError
from app.schemas.chat import AskQuestionResponse, GroundedAnswer, MessageOut
from app.services.llm_provider import (
    EmbeddingProvider,
    LLMProvider,
    verify_and_normalize_grounded_answer,
)
from app.services.repository import DocumentRepository

logger = logging.getLogger(__name__)


def _supports_kwarg(fn: Callable[..., object], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


class QuestionCancellationStore(ABC):
    """Short-lived per-user question cancellation state."""

    @abstractmethod
    def register_active(self, user_id: str, question_id: str) -> None:
        """Bind question_id ownership to user_id."""

    @abstractmethod
    def cancel(self, user_id: str, question_id: str) -> None:
        """Mark question_id cancelled for user_id; fail if owned by another user."""

    @abstractmethod
    def is_cancelled(self, user_id: str, question_id: str) -> bool:
        """Return True when (user_id, question_id) was cancelled."""


class InMemoryQuestionCancellationStore(QuestionCancellationStore):
    """Thread-safe in-memory cancellation store for offline tests and Redis fallback."""

    def __init__(self, ttl_seconds: int = 300) -> None:
        self._ttl_seconds = max(10, int(ttl_seconds))
        self._owners: dict[str, tuple[str, float]] = {}
        self._cancelled: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        expired_owners = [qid for qid, (_, exp) in self._owners.items() if exp <= now]
        for qid in expired_owners:
            self._owners.pop(qid, None)
        expired_cancels = [k for k, exp in self._cancelled.items() if exp <= now]
        for k in expired_cancels:
            self._cancelled.pop(k, None)

    def register_active(self, user_id: str, question_id: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            existing = self._owners.get(question_id)
            if existing is not None and existing[0] != user_id:
                raise NotFoundError("Question not found.")
            self._owners[question_id] = (user_id, now + self._ttl_seconds)

    def cancel(self, user_id: str, question_id: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            existing = self._owners.get(question_id)
            if existing is not None and existing[0] != user_id:
                raise NotFoundError("Question not found.")
            self._owners[question_id] = (user_id, now + self._ttl_seconds)
            self._cancelled[(user_id, question_id)] = now + self._ttl_seconds

    def is_cancelled(self, user_id: str, question_id: str) -> bool:
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            exp = self._cancelled.get((user_id, question_id))
            return exp is not None and exp > now


class RedisQuestionCancellationStore(QuestionCancellationStore):
    """Short-lived Redis flag store for stopping in-flight QA execution."""

    def __init__(self, redis_url: str, ttl_seconds: int = 300) -> None:
        self._redis_url = redis_url
        self._ttl_seconds = max(10, int(ttl_seconds))
        self._fallback = InMemoryQuestionCancellationStore(ttl_seconds=self._ttl_seconds)
        self._client = None

    def _get_client(self):
        if self._client is None:
            import redis

            self._client = redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=1,
                socket_timeout=1,
            )
        return self._client

    def _owner_key(self, question_id: str) -> str:
        return f"qa_owner:{question_id}"

    def _cancel_key(self, user_id: str, question_id: str) -> str:
        return f"qa_cancel:{user_id}:{question_id}"

    def register_active(self, user_id: str, question_id: str) -> None:
        try:
            client = self._get_client()
            owner_key = self._owner_key(question_id)
            owner = client.get(owner_key)
            if owner is not None and owner != user_id:
                raise NotFoundError("Question not found.")
            client.setex(owner_key, self._ttl_seconds, user_id)
        except NotFoundError:
            raise
        except Exception as exc:
            logger.warning("Redis unavailable registering question owner, using fallback: %s", exc)
            self._fallback.register_active(user_id, question_id)

    def cancel(self, user_id: str, question_id: str) -> None:
        try:
            client = self._get_client()
            owner_key = self._owner_key(question_id)
            owner = client.get(owner_key)
            if owner is not None and owner != user_id:
                raise NotFoundError("Question not found.")
            pipe = client.pipeline()
            pipe.setex(owner_key, self._ttl_seconds, user_id)
            pipe.setex(self._cancel_key(user_id, question_id), self._ttl_seconds, "1")
            pipe.execute()
        except NotFoundError:
            raise
        except Exception as exc:
            logger.warning("Redis unavailable setting question cancel flag, using fallback: %s", exc)
            self._fallback.cancel(user_id, question_id)

    def is_cancelled(self, user_id: str, question_id: str) -> bool:
        try:
            client = self._get_client()
            return bool(client.get(self._cancel_key(user_id, question_id)))
        except Exception as exc:
            logger.warning("Redis unavailable reading question cancel flag, using fallback: %s", exc)
            return self._fallback.is_cancelled(user_id, question_id)


class QAEngine:
    """Conversational, grounded Question Answering with follow-ups and numerical reasoning."""

    def __init__(
        self,
        repo: DocumentRepository,
        llm: LLMProvider,
        settings: Settings | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.repo = repo
        self.llm = llm
        self.embedder: EmbeddingProvider = embedder or llm
        self.cfg = settings or get_settings()

    def ask(
        self,
        user_id: str,
        conversation_id: str,
        question: str,
        document_ids: list[str] | None = None,
        question_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> AskQuestionResponse:
        def _ensure_active() -> None:
            if cancel_check is not None and cancel_check():
                raise QuestionCancelledError()

        conv = self.repo.get_conversation(user_id=user_id, conversation_id=conversation_id)
        if document_ids:
            for doc_id in document_ids:
                self.repo.get_document(user_id=user_id, document_id=doc_id)
        history = [
            {"role": m.role, "content": m.content}
            for m in conv.messages[-(self.cfg.max_history_turns * 2) :]
        ]

        # Check before retrieval & query contextualization.
        _ensure_active()
        if _supports_kwarg(self.llm.contextualize_query, "cancel_check"):
            search_query = self.llm.contextualize_query(
                question=question, history=history, cancel_check=cancel_check
            )
        else:
            search_query = self.llm.contextualize_query(question=question, history=history)

        _ensure_active()
        if _supports_kwarg(self.embedder.embed_texts, "cancel_check"):
            query_embedding = self.embedder.embed_texts(
                [search_query], task_type="RETRIEVAL_QUERY", cancel_check=cancel_check
            )[0]
        else:
            query_embedding = self.embedder.embed_texts(
                [search_query], task_type="RETRIEVAL_QUERY"
            )[0]

        _ensure_active()
        retrieved = self.repo.hybrid_search(
            user_id=user_id,
            query_text=search_query,
            query_embedding=query_embedding,
            top_k=self.cfg.retrieval_top_k,
            dense_candidates=self.cfg.retrieval_dense_candidates,
            sparse_candidates=self.cfg.retrieval_sparse_candidates,
            document_ids=document_ids,
            embedding_model=self.cfg.gemini_embedding_model,
            embedding_dim=self.cfg.embedding_dim,
        )

        _ensure_active()
        if not retrieved:
            grounded = GroundedAnswer(
                answer=(
                    "Insufficient information: no indexed documents or relevant passages were found "
                    "for your account. Upload and wait for documents to finish processing before querying."
                ),
                insufficient_information=True,
                missing_information_details="No active document chunks matched your query.",
            )
        else:
            evidence_blocks = [asdict(ch) for ch in retrieved]
            if _supports_kwarg(self.llm.generate_grounded_answer, "cancel_check"):
                raw_grounded = self.llm.generate_grounded_answer(
                    question=question,
                    evidence_blocks=evidence_blocks,
                    history=history,
                    cancel_check=cancel_check,
                )
            else:
                raw_grounded = self.llm.generate_grounded_answer(
                    question=question,
                    evidence_blocks=evidence_blocks,
                    history=history,
                )
            _ensure_active()
            grounded = verify_and_normalize_grounded_answer(raw_grounded, evidence_blocks)

        # Check right before saving so a stopped question saves no user or assistant message.
        _ensure_active()
        is_first_turn = len(conv.messages) == 0
        title_update = question[:60] + ("..." if len(question) > 60 else "") if is_first_turn else None

        user_msg = self.repo.add_message(
            user_id=user_id,
            conversation_id=conv.id,
            role="user",
            content=question,
            new_title=title_update,
        )
        assistant_msg = self.repo.add_message(
            user_id=user_id,
            conversation_id=conv.id,
            role="assistant",
            content=grounded.answer,
            structured_response=grounded.model_dump(),
        )

        return AskQuestionResponse(
            conversation_id=conv.id,
            question_id=question_id or "",
            user_message=MessageOut(
                id=user_msg.id,
                role=user_msg.role,
                content=user_msg.content,
                structured_response=None,
                created_at=user_msg.created_at,
            ),
            assistant_message=MessageOut(
                id=assistant_msg.id,
                role=assistant_msg.role,
                content=assistant_msg.content,
                structured_response=grounded,
                created_at=assistant_msg.created_at,
            ),
        )
