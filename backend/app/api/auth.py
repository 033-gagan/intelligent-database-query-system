from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPAuthorizationCredentials

from app.api.deps import (
    bearer_scheme,
    get_client_ip,
    get_current_user,
    get_rate_limiter,
    get_repository,
    get_token_revocation_store,
)
from app.config import Settings, get_settings
from app.core.exceptions import UnauthorizedError
from app.core.rate_limit import RateLimiter
from app.core.security import (
    TokenRevocationStore,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.db.models import User
from app.schemas.auth import TokenResponse, UserLoginRequest, UserOut, UserRegisterRequest
from app.services.repository import DocumentRepository

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def _to_user_out(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        created_at=user.created_at,
    )


@router.post("/register", response_model=TokenResponse, status_code=201)
def register(
    payload: UserRegisterRequest,
    request: Request,
    repo: DocumentRepository = Depends(get_repository),
    limiter: RateLimiter = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    if settings.rate_limit_enabled:
        limiter.check(f"auth:register:{get_client_ip(request)}", settings.auth_rate_limit_per_minute)
    pw_hash = hash_password(payload.password)
    user = repo.create_user(
        email=payload.email,
        full_name=payload.full_name,
        password_hash=pw_hash,
    )
    token = create_access_token(
        subject=user.id,
        extra_claims={"email": user.email},
        settings=settings,
    )
    return TokenResponse(access_token=token, user=_to_user_out(user))


@router.post("/login", response_model=TokenResponse)
def login(
    payload: UserLoginRequest,
    request: Request,
    repo: DocumentRepository = Depends(get_repository),
    limiter: RateLimiter = Depends(get_rate_limiter),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    if settings.rate_limit_enabled:
        limiter.check(f"auth:login:{get_client_ip(request)}", settings.auth_rate_limit_per_minute)
    user = repo.get_user_by_email(payload.email)
    if not user or not verify_password(payload.password, user.password_hash):
        raise UnauthorizedError("Invalid email or password.")
    token = create_access_token(
        subject=user.id,
        extra_claims={"email": user.email},
        settings=settings,
    )
    return TokenResponse(access_token=token, user=_to_user_out(user))


@router.post("/logout", status_code=204)
def logout(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    _current_user: User = Depends(get_current_user),
    revocation_store: TokenRevocationStore = Depends(get_token_revocation_store),
    settings: Settings = Depends(get_settings),
) -> None:
    if credentials and credentials.credentials:
        payload = decode_access_token(credentials.credentials, settings=settings)
        jti = payload.get("jti")
        exp = payload.get("exp")
        if jti and exp:
            revocation_store.revoke(str(jti), exp)


@router.get("/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)) -> UserOut:
    return _to_user_out(current_user)
