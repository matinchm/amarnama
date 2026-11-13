"""Sign-up and sign-in rules."""

import uuid

from sqlalchemy import delete, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AuthenticationError, ValidationError
from app.core.security import hash_password, is_guest_name, verify_password
from app.projects.models import Project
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


async def adopt_guest_work(*, session: AsyncSession, guest_id: uuid.UUID | None, user: User) -> int:
    """Someone who worked as a guest and then signs up or signs in keeps that work: the guest's projects (with their datasets and
    saved models) move to the account and the empty guest account is removed. Returns the number of projects moved."""
    if guest_id is None:
        return 0
    guest = await UserRepository(session).get(guest_id)
    if guest is None or not is_guest_name(guest.username) or guest.id == user.id:
        return 0
    result = await session.execute(update(Project).where(Project.owner_id == guest.id).values(owner_id=user.id))
    await session.execute(delete(User).where(User.id == guest.id))
    return int(result.rowcount or 0)
