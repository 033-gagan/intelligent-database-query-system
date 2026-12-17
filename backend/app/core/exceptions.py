from fastapi import HTTPException, status


class AppError(Exception):
    """Base application exception mapped to structured HTTP error responses."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        code: str = "app_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class NotFoundError(AppError):
    def __init__(self, message: str = "Resource not found") -> None:
        super().__init__(message=message, status_code=status.HTTP_404_NOT_FOUND, code="not_found")


class UnauthorizedError(AppError):
    def __init__(self, message: str = "Invalid or missing authentication credentials") -> None:
        super().__init__(
            message=message, status_code=status.HTTP_401_UNAUTHORIZED, code="unauthorized"
        )


class ConflictError(AppError):
    def __init__(self, message: str = "Resource conflict") -> None:
        super().__init__(message=message, status_code=status.HTTP_409_CONFLICT, code="conflict")


class ValidationAppError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="validation_error",
        )


class ExternalServiceError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="external_service_error",
        )


class RateLimitError(AppError):
    def __init__(self, message: str = "Too many requests. Please slow down and try again.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code="rate_limit_exceeded",
        )


class QuestionCancelledError(AppError):
    def __init__(self, message: str = "Question generation stopped.") -> None:
        super().__init__(
            message=message,
            status_code=499,
            code="question_cancelled",
        )


def to_http_exception(err: AppError) -> HTTPException:
    return HTTPException(
        status_code=err.status_code,
        detail={"code": err.code, "message": err.message},
    )
