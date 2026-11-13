"""FastAPI application: middleware, routers, static files and error pages."""

import asyncio
from contextlib import asynccontextmanager
import mimetypes
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.middleware.sessions import SessionMiddleware

from app.analysis.views import router as workspace_router
from app.core.config import settings
from app.core.exceptions import AppError, AuthenticationError
from app.core.database import get_session
from app.core.guests import erase_users, purge_loop
from app.core.http import redirect
from app.core.i18n import DEFAULT_LANGUAGE, LANGUAGES, current_language
from app.core.security import current_user, is_guest_name, verify_csrf
from app.core.templates import render
from app.datasets.views import router as datasets_router
from app.hypothesis.views import router as tests_router
from app.exports.views import router as exports_router
from app.projects.views import router as projects_router
from app.regression.post_views import router as post_router
from app.regression.views import router as regression_router
from app.users.views import router as users_router

LANGUAGE_COOKIE = "lang"

@asynccontextmanager
async def lifespan(_: FastAPI):
    cleanup = asyncio.create_task(purge_loop()) if (settings.GUEST_ENABLED or not settings.AUTH_ENABLED) else None
    yield
    if cleanup:
        cleanup.cancel()


app = FastAPI(title=settings.APP_NAME, docs_url=None if settings.is_production else "/docs", redoc_url=None, lifespan=lifespan)
# accounts and guests with sign-in available: a two-week cookie; the old single-mode guest setup: a browser-session cookie
app.add_middleware(SessionMiddleware, secret_key=settings.SECRET_KEY, same_site="lax", https_only=settings.is_production,
                   max_age=14 * 24 * 3600 if settings.AUTH_ENABLED else None)
mimetypes.add_type("font/woff2", ".woff2")   # the slim image has no system MIME table entry for it: it was sent as text/plain


class CachedStaticFiles(StaticFiles):
    """Static files with browser/CDN caching. Versioned URLs (`?v=` from templates, or a version in a
    vendor file name) never change, so they are cached for a year; anything else for an hour."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            versioned = b"v=" in scope.get("query_string", b"") or path.startswith("vendor/")
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if versioned else "public, max-age=3600"
        return response


app.mount("/static", CachedStaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.middleware("http")
async def language_middleware(request: Request, call_next):
    """The interface language comes from the `lang` cookie (Persian by default)."""
    language = request.cookies.get(LANGUAGE_COOKIE, DEFAULT_LANGUAGE)
    token = current_language.set(language if language in LANGUAGES else DEFAULT_LANGUAGE)
    try:
        return await call_next(request)
    finally:
        current_language.reset(token)


for router in (projects_router, workspace_router, datasets_router, tests_router, regression_router, post_router, exports_router):
    app.include_router(router)

if settings.AUTH_ENABLED:
    app.include_router(users_router)
else:                                       # login switched off: auth pages lead straight to the projects
    @app.get("/login", include_in_schema=False)
    @app.get("/signup", include_in_schema=False)
    async def auth_disabled():
        return RedirectResponse("/projects", status_code=303)


@app.get("/", name="landing")
async def landing(request: Request):
    return render(request, "landing.html")


@app.post("/session/end", name="end_session", dependencies=[Depends(verify_csrf)])
async def end_session(request: Request, user=Depends(current_user), session: AsyncSession = Depends(get_session)):
    """Guests: erase everything this visitor uploaded and forget the session (an account is only signed out; use /logout)."""
    if is_guest_name(user.username):
        await erase_users(session, [user.id])
    request.session.clear()
    return RedirectResponse("/", status_code=303)


@app.get("/lang/{code}", name="set_language")
async def set_language(request: Request, code: str):
    back = request.headers.get("referer") or "/"
    response = RedirectResponse(back, status_code=303)
    if code in LANGUAGES:
        response.set_cookie(LANGUAGE_COOKIE, code, max_age=365 * 24 * 3600, samesite="lax")
    return response


@app.get("/health", include_in_schema=False)
async def health():
    return {"status": "ok"}


@app.exception_handler(AuthenticationError)
async def authentication_error(request: Request, error: AuthenticationError):
    if error.message_key == "auth.csrf":
        return render(request, "error.html", {"message": error.message_key}, status_code=403)
    target = f"/login?next={request.url.path}"
    return redirect(request, target)


@app.exception_handler(AppError)
async def app_error(request: Request, error: AppError):
    return render(request, "error.html", {"message": error.message_key, "params": error.params}, status_code=error.status_code)
