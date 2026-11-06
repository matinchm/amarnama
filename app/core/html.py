"""Small helpers for building trusted HTML fragments in Python (interpretation sentences, chart labels)."""

from markupsafe import Markup, escape


def bdi(text: object) -> Markup:
    """Isolate mixed-direction text (English column names inside Persian sentences)."""
    return Markup("<bdi>{}</bdi>").format(text)


def esc(text: object) -> str:
    return str(escape(text))
