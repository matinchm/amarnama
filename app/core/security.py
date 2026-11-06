"""Password hashing, the session-based login and CSRF protection."""

import secrets
import uuid

import bcrypt
from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_session
from app.core.exceptions import AuthenticationError

SESSION_USER_KEY = "user_id"
SESSION_CSRF_KEY = "csrf"
SESSION_GUEST_KEY = "guest_id"
GUEST_PREFIX = "guest-"
UNUSABLE_HASH = "!"                  # not a bcrypt hash: verify_password() is always False, so a guest can never sign in
CSRF_HEADER = "X-CSRF-Token"
CSRF_FIELD = "csrf_token"


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), password_hash.encode())
    except ValueError:
        return False


def login(request: Request, user_id: uuid.UUID) -> None:
    request.session.clear()                       # new session on login: no fixation
    request.session[SESSION_USER_KEY] = str(user_id)
    request.session[SESSION_CSRF_KEY] = secrets.token_urlsafe(32)


def logout(request: Request) -> None:
    request.session.clear()


def csrf_token(request: Request) -> str:
    token = request.session.get(SESSION_CSRF_KEY)
    if not token:
        token = secrets.token_urlsafe(32)
        request.session[SESSION_CSRF_KEY] = token
    return token


async def verify_csrf(request: Request) -> None:
    """Every state-changing request must echo the session token (HTMX sends it as a header)."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    sent = request.headers.get(CSRF_HEADER)
    if not sent:
        form = await request.form()
        sent = form.get(CSRF_FIELD)
    expected = request.session.get(SESSION_CSRF_KEY)
    if not expected or not isinstance(sent, str) or not secrets.compare_digest(sent, expected):
        raise AuthenticationError("auth.csrf")


def session_user_id(request: Request) -> uuid.UUID | None:
    raw = request.session.get(SESSION_USER_KEY)
    try:
        return uuid.UUID(raw) if raw else None
    except ValueError:
        return None


async def current_user(request: Request, session: AsyncSession = Depends(get_session)):
    """Dependency: the signed-in user, or AuthenticationError (rendered as a redirect to login)."""
    from app.users.models import User
    from app.users.repository import UserRepository   # local import: users depends on core, not the reverse

    repo = UserRepository(session)
    if not settings.AUTH_ENABLED:                      # guest mode: a private, temporary account per browser session
        user = await guest_user(request, repo)
        request.state.user = user
        return user

    user_id = session_user_id(request)
    user = await repo.get(user_id) if user_id else None
    if user is None:
        raise AuthenticationError()
    request.state.user = user
    return user


async def guest_user(request: Request, repo) -> "User":
    """The visitor's guest account: created on first use, remembered in the session cookie, and kept alive
    by activity (`updated_at`) so the cleanup job only removes abandoned ones."""
    from datetime import timedelta

    from app.core.database import utcnow
    from app.users.models import User

    raw = request.session.get(SESSION_GUEST_KEY)
    try:
        user = await repo.get(uuid.UUID(raw)) if raw else None
    except ValueError:
        user = None
    if user is None:
        user = await repo.add(User(username=f"{GUEST_PREFIX}{secrets.token_hex(6)}", password_hash=UNUSABLE_HASH, language="fa"))
        request.session[SESSION_GUEST_KEY] = str(user.id)
    elif utcnow() - user.updated_at > timedelta(minutes=2):
        user.updated_at = utcnow()                     # at most one write per two minutes
    return user
