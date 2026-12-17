from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class CitationItem(BaseModel):
    document_id: str
    document_name: str
    version_number: int
    page_number: int
    chunk_type: str
    snippet: str


class DirectFactItem(BaseModel):
    fact: str
    document_name: str
    version_number: int
    page_number: int
    evidence_snippet: str


class CalculationItem(BaseModel):
    label: str
    formula: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    result: str
    unit: str | None = None
    source_references: list[str] = Field(default_factory=list)


class ConflictSource(BaseModel):
    document_name: str
    version_number: int
    page_number: int
    claim: str


class ConflictItem(BaseModel):
    description: str
    sources: list[ConflictSource] = Field(default_factory=list)


class GroundedAnswer(BaseModel):
    answer: str
    direct_facts: list[DirectFactItem] = Field(default_factory=list)
    calculations: list[CalculationItem] = Field(default_factory=list)
    conflicts: list[ConflictItem] = Field(default_factory=list)
    insufficient_information: bool = False
    missing_information_details: str | None = None
    citations: list[CitationItem] = Field(default_factory=list)


class AskQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    document_ids: list[str] | None = None
    question_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )


class CancelQuestionResponse(BaseModel):
    status: str
    question_id: str


class CreateConversationRequest(BaseModel):
    title: str | None = Field(default=None, max_length=255)


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    structured_response: GroundedAnswer | None = None
    created_at: datetime


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut] = []


class AskQuestionResponse(BaseModel):
    conversation_id: str
    question_id: str = ""
    user_message: MessageOut
    assistant_message: MessageOut
