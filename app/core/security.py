"""Password hashing, the session-based login and CSRF protection."""

import secrets
import uuid
from typing import TYPE_CHECKING

import bcrypt
from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_session
from app.core.exceptions import AuthenticationError

if TYPE_CHECKING:
    from app.users.models import User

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


def session_guest_id(request: Request) -> uuid.UUID | None:
    raw = request.session.get(SESSION_GUEST_KEY)
    try:
        return uuid.UUID(raw) if raw else None
    except ValueError:
        return None


def is_guest_name(username: str) -> bool:
    return username.startswith(GUEST_PREFIX)


def start_guest_session(request: Request, user_id: uuid.UUID) -> None:
    """Switch the browser session to this guest (a fresh session: no fixation)."""
    request.session.clear()
    request.session[SESSION_GUEST_KEY] = str(user_id)
    request.session[SESSION_CSRF_KEY] = secrets.token_urlsafe(32)


async def current_user(request: Request, session: AsyncSession = Depends(get_session)):
    """Dependency: the signed-in account, or the visitor's guest account, or AuthenticationError (a redirect to the sign-in page)."""
    from app.users.repository import UserRepository   # local import: users depends on core, not the reverse

    repo = UserRepository(session)
    if not settings.AUTH_ENABLED:                      # single-mode setup: a private, temporary account per browser session
        user = await guest_user(request, repo)
        request.state.user = user
        return user

    user_id = session_user_id(request)
    user = await repo.get(user_id) if user_id else None
    if user is None and settings.GUEST_ENABLED:
        user = await existing_guest(request, repo)
    if user is None:
        raise AuthenticationError()
    request.state.user = user
    return user


async def existing_guest(request: Request, repo):
    """The guest account of this browser session (kept alive by activity), or None. Never creates one."""
    from datetime import timedelta

    from app.core.database import utcnow

    guest_id = session_guest_id(request)
    user = await repo.get(guest_id) if guest_id else None
    if user is not None and not is_guest_name(user.username):
        return None
    if user is not None and utcnow() - user.updated_at > timedelta(minutes=2):
        user.updated_at = utcnow()                     # at most one write per two minutes
    return user


async def create_guest(repo):
    from app.users.models import User

    return await repo.add(User(username=f"{GUEST_PREFIX}{secrets.token_hex(6)}", password_hash=UNUSABLE_HASH, language="fa"))


async def guest_user(request: Request, repo) -> "User":
    """Single-mode setup: the visitor's guest account, created on first use and remembered in the session cookie."""
    user = await existing_guest(request, repo)
    if user is None:
        user = await create_guest(repo)
        request.session[SESSION_GUEST_KEY] = str(user.id)
    return user
