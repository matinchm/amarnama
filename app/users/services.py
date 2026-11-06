"""Sign-up and sign-in rules."""

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AuthenticationError, ValidationError
from app.core.security import hash_password, verify_password
from app.users.models import User
from app.users.repository import UserRepository
from app.users.schemas import Credentials, SignupForm


async def register(*, session: AsyncSession, form: SignupForm, language: str) -> User:
    if form.password != form.password_confirm:
        raise ValidationError("auth.passwordMismatch")
    repo = UserRepository(session)
    if await repo.get_by_username(form.username):
        raise ValidationError("auth.usernameTaken")
    try:
        return await repo.add(User(username=form.username, password_hash=hash_password(form.password), language=language))
    except IntegrityError as error:                    # two sign-ups racing for the same name
        raise ValidationError("auth.usernameTaken") from error


async def authenticate(*, session: AsyncSession, credentials: Credentials) -> User:
    user = await UserRepository(session).get_by_username(credentials.username)
    if user is None or not verify_password(credentials.password, user.password_hash):
        raise AuthenticationError("auth.invalid")
    return user
