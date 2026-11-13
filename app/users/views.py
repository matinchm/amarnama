"""Login, sign-up and logout pages."""

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_session
from app.core.exceptions import AppError
from app.core.i18n import current_language
from app.core.config import settings
from app.core.security import create_guest, login, logout, session_guest_id, session_user_id, start_guest_session, verify_csrf
from app.core.templates import render
from app.users.schemas import Credentials, SignupForm
from app.users.repository import UserRepository
from app.users.services import adopt_guest_work, authenticate, register

router = APIRouter(tags=["auth"])


def _first_error_key(error: PydanticValidationError) -> str:
    message = error.errors()[0].get("msg", "")
    return message.removeprefix("Value error, ") if message.startswith("Value error, auth.") else "auth.invalidForm"


@router.get("/login", name="login_page")
async def login_page(request: Request, next: str = "/projects"):
    if session_user_id(request):
        return RedirectResponse("/projects", status_code=303)
    return render(request, "auth/login.html", {"next": next, "guest_enabled": settings.GUEST_ENABLED})


@router.post("/login", name="login", dependencies=[Depends(verify_csrf)])
async def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    next: str = Form("/projects"),
    session: AsyncSession = Depends(get_session),
):
    try:
        user = await authenticate(session=session, credentials=Credentials(username=username, password=password))
    except AppError as error:
        return render(request, "auth/login.html", {"error": error.message_key, "username": username, "next": next, "guest_enabled": settings.GUEST_ENABLED}, status_code=400)
    guest_id = session_guest_id(request)
    await adopt_guest_work(session=session, guest_id=guest_id, user=user)       # work done as a guest moves to the account
    login(request, user.id)
    safe_next = next if next.startswith("/") and not next.startswith("//") else "/projects"   # no open redirects
    return RedirectResponse(safe_next, status_code=303)


@router.get("/signup", name="signup_page")
async def signup_page(request: Request):
    if session_user_id(request):
        return RedirectResponse("/projects", status_code=303)
    return render(request, "auth/signup.html")


@router.post("/signup", name="signup", dependencies=[Depends(verify_csrf)])
async def signup_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    password_confirm: str = Form(...),
    session: AsyncSession = Depends(get_session),
):
    try:
        form = SignupForm(username=username, password=password, password_confirm=password_confirm)
        user = await register(session=session, form=form, language=current_language.get())
    except PydanticValidationError as error:
        return render(request, "auth/signup.html", {"error": _first_error_key(error), "username": username}, status_code=400)
    except AppError as error:
        return render(request, "auth/signup.html", {"error": error.message_key, "username": username}, status_code=400)
    guest_id = session_guest_id(request)
    await adopt_guest_work(session=session, guest_id=guest_id, user=user)
    login(request, user.id)
    return RedirectResponse("/projects?welcome=1", status_code=303)


@router.post("/guest", name="guest", dependencies=[Depends(verify_csrf)])
async def guest_submit(request: Request, session: AsyncSession = Depends(get_session)):
    """"Continue as guest": a private, temporary account. Nothing is kept after the idle time or when the guest ends the session."""
    if not settings.GUEST_ENABLED:
        return RedirectResponse("/login", status_code=303)
    user = await create_guest(UserRepository(session))
    start_guest_session(request, user.id)
    return RedirectResponse("/projects", status_code=303)


@router.post("/logout", name="logout", dependencies=[Depends(verify_csrf)])
async def logout_submit(request: Request):
    logout(request)
    return RedirectResponse("/", status_code=303)
