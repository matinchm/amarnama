"""Domain errors. Services raise these; the HTTP layer turns them into responses."""


class AppError(Exception):
    """Base class. `message_key` is an i18n key shown to the user."""

    status_code = 400
    message_key = "err.generic"

    def __init__(self, message_key: str | None = None, **params: object) -> None:
        super().__init__(message_key or self.message_key)
        if message_key:
            self.message_key = message_key
        self.params = params


class NotFoundError(AppError):
    status_code = 404
    message_key = "err.notFound"


class PermissionDeniedError(AppError):
    status_code = 403
    message_key = "err.forbidden"


class AuthenticationError(AppError):
    status_code = 401
    message_key = "auth.required"


class ValidationError(AppError):
    status_code = 422
