from datetime import datetime
from pydantic import BaseModel


class DocumentVersionOut(BaseModel):
    id: str
    version_number: int
    filename: str
    file_size_bytes: int
    sha256: str
    status: str
    processing_stage: str
    page_count: int
    chunk_count: int
    embedding_model: str | None = None
    embedding_dim: int | None = None
    error_message: str | None = None
    is_current: bool
    created_at: datetime
    completed_at: datetime | None = None


class DocumentOut(BaseModel):
    id: str
    title: str
    original_filename: str
    current_version_number: int
    latest_status: str
    latest_stage: str
    page_count: int
    chunk_count: int
    embedding_model: str | None = None
    embedding_dim: int | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    versions: list[DocumentVersionOut] = []


class DocumentUploadResponse(BaseModel):
    uploaded: list[DocumentOut]


class DeleteDocumentResponse(BaseModel):
    deleted: bool
    document_id: str
