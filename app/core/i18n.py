"""Persian/English text. The language of the current request lives in a context variable,
so templates, services and report builders all translate consistently."""

import json
import re
from contextvars import ContextVar
from functools import cache
from pathlib import Path

LANGUAGES = ("fa", "en")
DEFAULT_LANGUAGE = "fa"
_DIR = Path(__file__).resolve().parent.parent / "i18n"
_PLACEHOLDER = re.compile(r"\{(\w+)\}")

current_language: ContextVar[str] = ContextVar("current_language", default=DEFAULT_LANGUAGE)


@cache
def dictionary(language: str) -> dict[str, str]:
    return json.loads((_DIR / f"{language}.json").read_text(encoding="utf-8"))


def translate(language: str, key: str, **params: object) -> str:
    """Translate `key`, falling back to Persian, then to the key itself. `{name}` placeholders are filled."""
    text = dictionary(language).get(key) or dictionary(DEFAULT_LANGUAGE).get(key) or key
    return _PLACEHOLDER.sub(lambda m: str(params.get(m.group(1), m.group(0))), text)


def t(key: str, **params: object) -> str:
    return translate(current_language.get(), key, **params)


def direction(language: str | None = None) -> str:
    return "rtl" if (language or current_language.get()) == "fa" else "ltr"
