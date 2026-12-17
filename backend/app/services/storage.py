from abc import ABC, abstractmethod
import io
import logging
import re

from minio import Minio
from minio.error import S3Error

from app.config import Settings, get_settings
from app.core.exceptions import ExternalServiceError, NotFoundError

logger = logging.getLogger(__name__)


def sanitize_filename(filename: str) -> str:
    """Keep filename safe for object storage keys."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", filename.strip())
    return cleaned or "document.pdf"


def build_storage_key(user_id: str, document_id: str, version_number: int, filename: str) -> str:
    """Build strictly tenant-scoped MinIO object key."""
    safe_name = sanitize_filename(filename)
    return f"users/{user_id}/documents/{document_id}/v{version_number}/{safe_name}"


class StorageBackend(ABC):
    """Abstract binary document storage interface."""

    @abstractmethod
    def ensure_ready(self) -> None:
        """Ensure target bucket/namespace exists."""

    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        """Store object bytes."""

    @abstractmethod
    def get_bytes(self, key: str) -> bytes:
        """Retrieve object bytes."""

    @abstractmethod
    def delete_object(self, key: str) -> None:
        """Delete a single object if it exists."""

    @abstractmethod
    def delete_prefix(self, prefix: str) -> None:
        """Delete all objects matching a key prefix."""


class MinIOStorage(StorageBackend):
    """MinIO S3-compatible document storage backend."""

    def __init__(self, settings: Settings | None = None) -> None:
        cfg = settings or get_settings()
        self.bucket = cfg.minio_bucket
        self.client = Minio(
            cfg.minio_endpoint,
            access_key=cfg.minio_access_key,
            secret_key=cfg.minio_secret_key,
            secure=cfg.minio_secure,
        )

    def ensure_ready(self) -> None:
        try:
            if not self.client.bucket_exists(self.bucket):
                self.client.make_bucket(self.bucket)
                logger.info("Created MinIO bucket '%s'", self.bucket)
        except S3Error as exc:
            raise ExternalServiceError(f"MinIO bucket initialization failed: {exc}") from exc

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        try:
            self.ensure_ready()
            self.client.put_object(
                self.bucket,
                key,
                io.BytesIO(data),
                length=len(data),
                content_type=content_type,
            )
        except S3Error as exc:
            raise ExternalServiceError(f"Failed to upload object '{key}' to MinIO: {exc}") from exc

    def get_bytes(self, key: str) -> bytes:
        response = None
        try:
            response = self.client.get_object(self.bucket, key)
            return response.read()
        except S3Error as exc:
            if exc.code == "NoSuchKey":
                raise NotFoundError("Stored document file not found") from exc
            raise ExternalServiceError(f"Failed to read object '{key}' from MinIO: {exc}") from exc
        finally:
            if response is not None:
                response.close()
                response.release_conn()

    def delete_object(self, key: str) -> None:
        try:
            self.client.remove_object(self.bucket, key)
        except S3Error as exc:
            logger.error("Failed to delete MinIO object '%s': %s", key, exc)

    def delete_prefix(self, prefix: str) -> None:
        try:
            objects = self.client.list_objects(self.bucket, prefix=prefix, recursive=True)
            for obj in objects:
                self.client.remove_object(self.bucket, obj.object_name)
        except S3Error as exc:
            logger.error("Failed to delete MinIO prefix '%s': %s", prefix, exc)


class InMemoryStorage(StorageBackend):
    """In-memory storage implementation for offline tests."""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}

    def ensure_ready(self) -> None:
        return None

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        self._objects[key] = data

    def get_bytes(self, key: str) -> bytes:
        if key not in self._objects:
            raise NotFoundError("Stored document file not found")
        return self._objects[key]

    def delete_object(self, key: str) -> None:
        self._objects.pop(key, None)

    def delete_prefix(self, prefix: str) -> None:
        keys = [k for k in self._objects if k.startswith(prefix)]
        for key in keys:
            del self._objects[key]
