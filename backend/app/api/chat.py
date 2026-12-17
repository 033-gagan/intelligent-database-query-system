import re
import uuid

from fastapi import APIRouter, Depends

from app.api.deps import (
    get_current_user,
    get_llm_provider,
    get_question_cancel_store,
    get_rate_limiter,
    get_repository,
)
from app.config import Settings, get_settings
from app.core.exceptions import ValidationAppError
from app.core.rate_limit import RateLimiter
from app.db.models import Conversation, Message, User
from app.schemas.chat import (
    AskQuestionRequest,
    AskQuestionResponse,
    CancelQuestionResponse,
    ConversationOut,
    CreateConversationRequest,
    GroundedAnswer,
    MessageOut,
)
from app.services.llm_provider import LLMProvider
from app.services.qa_engine import QAEngine, QuestionCancellationStore
from app.services.repository import DocumentRepository

router = APIRouter(prefix="/api/conversations", tags=["Conversations & QA"])
_QUESTION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _msg_to_out(msg: Message) -> MessageOut:
    structured = (
        GroundedAnswer.model_validate(msg.structured_response)
        if msg.structured_response
        else None
    )
    return MessageOut(
        id=msg.id,
        role=msg.role,
        content=msg.content,
        structured_response=structured,
        created_at=msg.created_at,
    )


def _conv_to_out(conv: Conversation, include_messages: bool = True) -> ConversationOut:
    return ConversationOut(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[_msg_to_out(m) for m in conv.messages] if include_messages else [],
    )


@router.post("", response_model=ConversationOut, status_code=201)
def create_conversation(
    payload: CreateConversationRequest | None = None,
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
) -> ConversationOut:
    title = (payload.title if payload and payload.title else "New Conversation").strip()
    conv = repo.create_conversation(user_id=current_user.id, title=title)
    return _conv_to_out(conv, include_messages=False)


@router.get("", response_model=list[ConversationOut])
def list_conversations(
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
) -> list[ConversationOut]:
    convs = repo.list_conversations(user_id=current_user.id)
    return [_conv_to_out(c, include_messages=False) for c in convs]


@router.get("/{conversation_id}", response_model=ConversationOut)
def get_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
) -> ConversationOut:
    conv = repo.get_conversation(user_id=current_user.id, conversation_id=conversation_id)
    return _conv_to_out(conv, include_messages=True)


@router.delete("/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
) -> None:
    repo.delete_conversation(user_id=current_user.id, conversation_id=conversation_id)


@router.post("/{conversation_id}/ask", response_model=AskQuestionResponse)
def ask_question(
    conversation_id: str,
    payload: AskQuestionRequest,
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
    llm: LLMProvider = Depends(get_llm_provider),
    cancel_store: QuestionCancellationStore = Depends(get_question_cancel_store),
    limiter: RateLimiter = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> AskQuestionResponse:
    if settings.rate_limit_enabled:
        limiter.check(f"ask:{current_user.id}", settings.ask_rate_limit_per_minute)
    question_id = payload.question_id or str(uuid.uuid4())
    cancel_store.register_active(user_id=current_user.id, question_id=question_id)
    engine = QAEngine(repo=repo, llm=llm, settings=settings)
    return engine.ask(
        user_id=current_user.id,
        conversation_id=conversation_id,
        question=payload.question,
        document_ids=payload.document_ids,
        question_id=question_id,
        cancel_check=lambda: cancel_store.is_cancelled(
            user_id=current_user.id,
            question_id=question_id,
        ),
    )


@router.post(
    "/{conversation_id}/questions/{question_id}/cancel",
    response_model=CancelQuestionResponse,
)
def cancel_question(
    conversation_id: str,
    question_id: str,
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
    cancel_store: QuestionCancellationStore = Depends(get_question_cancel_store),
) -> CancelQuestionResponse:
    if not _QUESTION_ID_RE.match(question_id):
        raise ValidationAppError("Invalid question_id format.")
    repo.get_conversation(user_id=current_user.id, conversation_id=conversation_id)
    cancel_store.cancel(user_id=current_user.id, question_id=question_id)
    return CancelQuestionResponse(status="cancelled", question_id=question_id)
