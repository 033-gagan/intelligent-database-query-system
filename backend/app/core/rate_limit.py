from abc import ABC, abstractmethod
from collections import defaultdict, deque
import logging
import threading
import time

from app.core.exceptions import RateLimitError

logger = logging.getLogger(__name__)


class RateLimiter(ABC):
    """Fixed/sliding-window rate limiter interface."""

    @abstractmethod
    def check(self, key: str, limit: int, window_seconds: int = 60) -> None:
        """Raise RateLimitError if key exceeds limit within window_seconds."""


class InMemoryRateLimiter(RateLimiter):
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: int = 60) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                raise RateLimitError()
            q.append(now)


class RedisRateLimiter(RateLimiter):
    """Redis-backed fixed-window rate limiter with in-memory fallback."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        self._fallback = InMemoryRateLimiter()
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

    def check(self, key: str, limit: int, window_seconds: int = 60) -> None:
        if limit <= 0:
            return
        bucket = int(time.time() // window_seconds)
        redis_key = f"rl:{key}:{bucket}"
        try:
            client = self._get_client()
            pipe = client.pipeline()
            pipe.incr(redis_key, 1)
            pipe.expire(redis_key, window_seconds + 2)
            count, _ = pipe.execute()
            if int(count) > limit:
                raise RateLimitError()
        except RateLimitError:
            raise
        except Exception as exc:
            logger.warning("Redis unavailable for rate limiting, using local fallback: %s", exc)
            self._fallback.check(key, limit, window_seconds)
