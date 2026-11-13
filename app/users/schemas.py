import re

from pydantic import BaseModel, ConfigDict, field_validator

from app.core.security import is_guest_name

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,40}$")


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    username: str
    password: str


class SignupForm(Credentials):
    password_confirm: str

    @field_validator("username")
    @classmethod
    def username_format(cls, value: str) -> str:
        if not USERNAME_PATTERN.match(value):
            raise ValueError("auth.usernameFormat")
        if is_guest_name(value.lower()):                 # guest accounts are erased automatically; a real account must never look like one
            raise ValueError("auth.usernameReserved")
        return value.lower()

    @field_validator("password")
    @classmethod
    def password_length(cls, value: str) -> str:
        if len(value) < 8:
            raise ValueError("auth.passwordShort")
        return value
