from contextlib import asynccontextmanager
import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.deps import get_storage
from app.api.documents import router as documents_router
from app.config import get_settings, validate_model_settings
from app.core.exceptions import AppError
from app.db.session import get_engine, init_db
from app.logging_config import configure_logging, request_id_ctx, user_id_ctx

logger = logging.getLogger(__name__)


def create_app(init_infrastructure: bool = True) -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        validate_model_settings(settings)
        if settings.environment.lower() == "production" and (
            settings.jwt_secret_key.startswith("change-me")
            or settings.jwt_secret_key.startswith("replace-with")
            or len(settings.jwt_secret_key) < 32
        ):
            raise RuntimeError(
                "Insecure JWT_SECRET_KEY configured in production environment; set a 32+ char secret."
            )
        if init_infrastructure:
            init_db()
            try:
                get_storage().ensure_ready()
            except Exception as exc:
                logger.warning("MinIO bucket check deferred: %s", exc)
        yield

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Multi-tenant Intelligent Document Query System with pgvector, MinIO, Celery, and Gemini.",
        lifespan=lifespan,
    )

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["http://localhost:3000", "http://localhost:5173"],
        allow_credentials=bool(origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        req_token = request_id_ctx.set(req_id)
        usr_token = user_id_ctx.set("-")
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            response.headers["X-Request-ID"] = req_id
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            response.headers.setdefault("X-Frame-Options", "DENY")
            response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
            response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            logger.info(
                "%s %s -> %s (%.2f ms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
            return response
        finally:
            request_id_ctx.reset(req_token)
            user_id_ctx.reset(usr_token)

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": {"code": "internal_error", "message": "An unexpected error occurred."}},
        )

    @app.get("/api/health", tags=["Health"])
    def health_check() -> dict[str, str]:
        return {"status": "ok", "service": "klarixa-backend"}

    @app.get("/api/health/ready", tags=["Health"])
    def readiness_check() -> JSONResponse:
        checks: dict[str, str] = {}
        healthy = True

        try:
            with get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            checks["postgres"] = "ok"
        except Exception as exc:
            checks["postgres"] = f"error: {exc}"
            healthy = False

        try:
            import redis as redis_lib

            r = redis_lib.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
            r.ping()
            checks["redis"] = "ok"
        except Exception as exc:
            checks["redis"] = f"error: {exc}"
            healthy = False

        try:
            get_storage().ensure_ready()
            checks["minio"] = "ok"
        except Exception as exc:
            checks["minio"] = f"error: {exc}"
            healthy = False

        return JSONResponse(
            status_code=200 if healthy else 503,
            content={"status": "ready" if healthy else "degraded", "checks": checks},
        )

    app.include_router(auth_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    return app


app = create_app(init_infrastructure=True)
