import hashlib
import logging
from pathlib import Path
import re

from fastapi import APIRouter, Depends, File, Response, UploadFile

from app.api.deps import (
    TaskDispatcher,
    get_current_user,
    get_rate_limiter,
    get_repository,
    get_storage,
    get_task_dispatcher,
)
from app.config import Settings, get_settings
from app.core.exceptions import ValidationAppError
from app.core.rate_limit import RateLimiter
from app.db.models import Document, DocumentVersion, User
from app.schemas.documents import (
    DeleteDocumentResponse,
    DocumentOut,
    DocumentUploadResponse,
    DocumentVersionOut,
)
from app.services.repository import DocumentRepository
from app.services.storage import StorageBackend, build_storage_key, sanitize_filename

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _version_to_out(ver: DocumentVersion) -> DocumentVersionOut:
    return DocumentVersionOut(
        id=ver.id,
        version_number=ver.version_number,
        filename=ver.filename,
        file_size_bytes=ver.file_size_bytes,
        sha256=ver.sha256,
        status=ver.status,
        processing_stage=ver.processing_stage,
        page_count=ver.page_count,
        chunk_count=ver.chunk_count,
        embedding_model=ver.embedding_model,
        embedding_dim=ver.embedding_dim,
        error_message=ver.error_message,
        is_current=ver.is_current,
        created_at=ver.created_at,
        completed_at=ver.completed_at,
    )


def _doc_to_out(doc: Document) -> DocumentOut:
    versions = sorted(doc.versions, key=lambda v: v.version_number, reverse=True)
    latest = versions[0] if versions else None
    current = next((v for v in versions if v.is_current), latest)
    return DocumentOut(
        id=doc.id,
        title=doc.title,
        original_filename=doc.original_filename,
        current_version_number=doc.current_version_number,
        latest_status=latest.status if latest else "pending",
        latest_stage=latest.processing_stage if latest else "queued",
        page_count=current.page_count if current else 0,
        chunk_count=current.chunk_count if current else 0,
        error_message=latest.error_message if latest else None,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        versions=[_version_to_out(v) for v in versions],
    )


async def _read_and_validate_pdf_upload(upload: UploadFile, max_mb: int) -> tuple[str, bytes]:
    raw_name = (upload.filename or "document.pdf").strip()
    clean_name = re.split(r"[/\\]", raw_name)[-1].strip() or "document.pdf"
    if not clean_name.lower().endswith(".pdf"):
        raise ValidationAppError(f"Only PDF files are supported (received '{clean_name}').")

    max_bytes = max_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        part = await upload.read(1024 * 1024)
        if not part:
            break
        total += len(part)
        if total > max_bytes:
            raise ValidationAppError(f"File '{clean_name}' exceeds {max_mb} MB limit.")
        chunks.append(part)

    data = b"".join(chunks)
    if not data:
        raise ValidationAppError(f"Uploaded file '{clean_name}' is empty.")
    if not data.lstrip().startswith(b"%PDF"):
        raise ValidationAppError(f"File '{clean_name}' does not appear to be a valid PDF.")
    return clean_name, data


@router.post("/upload", response_model=DocumentUploadResponse, status_code=202)
async def upload_documents(
    files: list[UploadFile] = File(...),
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
    storage: StorageBackend = Depends(get_storage),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
    limiter: RateLimiter = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> DocumentUploadResponse:
    if not files:
        raise ValidationAppError("At least one PDF file must be provided.")
    if settings.rate_limit_enabled:
        limiter.check(f"upload:{current_user.id}", settings.upload_rate_limit_per_minute)

    # Read and validate all uploaded files before creating any DB or MinIO state.
    prepared: list[tuple[str, bytes, str]] = []
    for upload in files:
        filename, raw_bytes = await _read_and_validate_pdf_upload(upload, settings.max_upload_size_mb)
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        prepared.append((filename, raw_bytes, sha256))

    uploaded_docs: list[DocumentOut] = []
    for filename, raw_bytes, sha256 in prepared:
        title = Path(filename).stem

        # Create initial record to get deterministic document_id, then persist binary in MinIO.
        placeholder_key = "pending"
        doc, ver = repo.create_document_with_version(
            user_id=current_user.id,
            title=title,
            filename=filename,
            storage_key=placeholder_key,
            file_size_bytes=len(raw_bytes),
            sha256=sha256,
        )
        storage_key = build_storage_key(
            user_id=current_user.id,
            document_id=doc.id,
            version_number=ver.version_number,
            filename=filename,
        )
        stored_ok = False
        try:
            storage.put_bytes(storage_key, raw_bytes, content_type="application/pdf")
            stored_ok = True
            repo.update_version_storage_key(
                user_id=current_user.id,
                version_id=ver.id,
                storage_key=storage_key,
            )
            dispatcher.enqueue_document_processing(version_id=ver.id, user_id=current_user.id)
        except Exception as exc:
            if stored_ok:
                try:
                    storage.delete_object(storage_key)
                except Exception:
                    logger.error("Failed to clean up orphaned MinIO object '%s'", storage_key)
            repo.update_version_status(
                user_id=current_user.id,
                version_id=ver.id,
                status="failed",
                processing_stage="upload_failed",
                error_message=str(exc),
            )
            raise
        doc = repo.get_document(user_id=current_user.id, document_id=doc.id)
        uploaded_docs.append(_doc_to_out(doc))

    return DocumentUploadResponse(uploaded=uploaded_docs)


@router.get("", response_model=list[DocumentOut])
def list_documents(
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
) -> list[DocumentOut]:
    docs = repo.list_documents(user_id=current_user.id)
    return [_doc_to_out(doc) for doc in docs]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
) -> DocumentOut:
    doc = repo.get_document(user_id=current_user.id, document_id=document_id)
    return _doc_to_out(doc)


@router.post("/{document_id}/versions", response_model=DocumentOut, status_code=202)
async def upload_document_revision(
    document_id: str,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
    storage: StorageBackend = Depends(get_storage),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
    limiter: RateLimiter = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> DocumentOut:
    if settings.rate_limit_enabled:
        limiter.check(f"upload:{current_user.id}", settings.upload_rate_limit_per_minute)
    filename, raw_bytes = await _read_and_validate_pdf_upload(file, settings.max_upload_size_mb)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    doc, ver = repo.add_document_version(
        user_id=current_user.id,
        document_id=document_id,
        filename=filename,
        storage_key="pending",
        file_size_bytes=len(raw_bytes),
        sha256=sha256,
    )
    storage_key = build_storage_key(
        user_id=current_user.id,
        document_id=doc.id,
        version_number=ver.version_number,
        filename=filename,
    )
    stored_ok = False
    try:
        storage.put_bytes(storage_key, raw_bytes, content_type="application/pdf")
        stored_ok = True
        repo.update_version_storage_key(
            user_id=current_user.id,
            version_id=ver.id,
            storage_key=storage_key,
        )
        dispatcher.enqueue_document_processing(version_id=ver.id, user_id=current_user.id)
    except Exception as exc:
        if stored_ok:
            try:
                storage.delete_object(storage_key)
            except Exception:
                logger.error("Failed to clean up orphaned MinIO object '%s'", storage_key)
        repo.update_version_status(
            user_id=current_user.id,
            version_id=ver.id,
            status="failed",
            processing_stage="upload_failed",
            error_message=str(exc),
        )
        raise
    updated = repo.get_document(user_id=current_user.id, document_id=document_id)
    return _doc_to_out(updated)


@router.get("/{document_id}/versions/{version_number}/download")
def download_document_version(
    document_id: str,
    version_number: int,
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    doc = repo.get_document(user_id=current_user.id, document_id=document_id)
    version = next((v for v in doc.versions if v.version_number == version_number), None)
    if not version:
        raise ValidationAppError(f"Version v{version_number} does not exist for this document.")
    pdf_bytes = storage.get_bytes(version.storage_key)
    safe_download_name = sanitize_filename(version.filename)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_download_name}"'},
    )


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    repo: DocumentRepository = Depends(get_repository),
    storage: StorageBackend = Depends(get_storage),
) -> DeleteDocumentResponse:
    storage_keys = repo.delete_document(user_id=current_user.id, document_id=document_id)
    for key in storage_keys:
        if key and key != "pending":
            storage.delete_object(key)
    return DeleteDocumentResponse(deleted=True, document_id=document_id)
