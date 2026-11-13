"""Jinja2 environment shared by every page: translation, direction, number formatting, CSRF token."""

import time
from pathlib import Path

from fastapi import Request
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from app.core import formatting
from app.core.config import settings
from app.core.html import bdi
from app.core.i18n import LANGUAGES, current_language, direction, t
from app.core.security import CSRF_FIELD, CSRF_HEADER, csrf_token, session_guest_id, session_user_id

_DIR = Path(__file__).resolve().parent.parent / "templates"

templates = Jinja2Templates(directory=str(_DIR))
env = templates.env
env.globals.update(
    t=lambda key, **params: Markup(t(key, **params)),   # dictionary strings may contain trusted <b>/<bdi> markup
    app_name=settings.APP_NAME,
    guest_hours=max(1, settings.GUEST_TTL_MINUTES // 60),
    languages=LANGUAGES,
    csrf_field=CSRF_FIELD,
    csrf_header=CSRF_HEADER,
    bdi=bdi,                                             # escape + isolate user text (column names) inside sentences
    asset_version=str(int(time.time())),                 # appended to CSS/JS URLs: a new deploy busts browser caches
)
env.filters.update(
    fmt=formatting.fmt,
    fmt_p=formatting.fmt_p,
    stars=formatting.stars,
    pct=formatting.fmt_percent,
    count=formatting.fmt_count,
)


def render(request: Request, name: str, context: dict | None = None, status_code: int = 200, headers: dict | None = None):
    """Render a template with the request-level globals every page needs."""
    language = current_language.get()
    base = {
        "request": request,
        "lang": language,
        "dir": direction(language),
        "user": getattr(request.state, "user", None),
        "signed_in": not settings.AUTH_ENABLED or session_user_id(request) is not None or (settings.GUEST_ENABLED and session_guest_id(request) is not None),
        "is_guest": not settings.AUTH_ENABLED or (session_user_id(request) is None and session_guest_id(request) is not None),
        "auth_enabled": settings.AUTH_ENABLED,
        "guest_enabled": settings.GUEST_ENABLED,
        "csrf_token": csrf_token(request),
        "is_htmx": request.headers.get("HX-Request") == "true",
    }
    return templates.TemplateResponse(request, name, {**base, **(context or {})}, status_code=status_code, headers=headers)
