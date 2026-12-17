from abc import ABC, abstractmethod
import hashlib
import hmac
import logging
import secrets
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)
PBKDF2_ITERATIONS = 310_000


def hash_password(password: str) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), PBKDF2_ITERATIONS
    ).hex()
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, iter_str, salt, expected_digest = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
    except ValueError:
        return False

    actual_digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations
    ).hex()
    return hmac.compare_digest(actual_digest, expected_digest)


def create_access_token(
    subject: str,
    extra_claims: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> str:
    """Create a signed HS256 JWT access token."""
    cfg = settings or get_settings()
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": subject,
        "jti": str(uuid.uuid4()),
        "type": "access",
        "iat": now,
        "exp": now + timedelta(minutes=cfg.jwt_expire_minutes),
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)


def decode_access_token(token: str, settings: Settings | None = None) -> dict[str, Any]:
    """Decode and validate an HS256 JWT access token."""
    cfg = settings or get_settings()
    payload = jwt.decode(token, cfg.jwt_secret_key, algorithms=[cfg.jwt_algorithm])
    if payload.get("type") not in (None, "access"):
        raise jwt.InvalidTokenError("Invalid token type.")
    return payload


class TokenRevocationStore(ABC):
    """Interface for revoking JWT access tokens by jti until expiration."""

    @abstractmethod
    def revoke(self, jti: str, exp_timestamp: int | float) -> None:
        ...

    @abstractmethod
    def is_revoked(self, jti: str) -> bool:
        ...


class InMemoryTokenRevocationStore(TokenRevocationStore):
    """Thread-safe in-memory JWT revocation store for offline tests."""

    def __init__(self) -> None:
        self._revoked: dict[str, float] = {}
        self._lock = threading.Lock()

    def revoke(self, jti: str, exp_timestamp: int | float) -> None:
        with self._lock:
            self._revoked[jti] = float(exp_timestamp)

    def is_revoked(self, jti: str) -> bool:
        now = time.time()
        with self._lock:
            expired = [k for k, exp in self._revoked.items() if exp <= now]
            for k in expired:
                del self._revoked[k]
            return jti in self._revoked


class RedisTokenRevocationStore(TokenRevocationStore):
    """Redis-backed JWT revocation store with safe in-memory fallback when Redis is unavailable."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        self._fallback = InMemoryTokenRevocationStore()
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

    def revoke(self, jti: str, exp_timestamp: int | float) -> None:
        ttl = max(1, int(float(exp_timestamp) - time.time()))
        try:
            self._get_client().setex(f"revoked_jti:{jti}", ttl, "1")
        except Exception as exc:
            logger.warning("Redis unavailable for token revocation, using local fallback: %s", exc)
            self._fallback.revoke(jti, exp_timestamp)

    def is_revoked(self, jti: str) -> bool:
        if self._fallback.is_revoked(jti):
            return True
        try:
            return bool(self._get_client().exists(f"revoked_jti:{jti}"))
        except Exception:
            return False
