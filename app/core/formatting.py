"""Number formatting shared by pages, reports and exports (one rule everywhere)."""

import math

from app.core.i18n import current_language


def fmt(value: object, digits: int = 4) -> str:
    """Statistics: `digits` significant digits, but never fewer than the integer part needs;
    no thousands separators (counts use fmt_count); scientific notation for extreme magnitudes."""
    if value is None:
        return "—"
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(x):
        return "—"
    if x == 0:
        return "0"
    magnitude = abs(x)
    if magnitude < 1e-4 or magnitude >= 1e9:
        return f"{x:.2e}"
    integer_digits = max(1, math.floor(math.log10(magnitude)) + 1)
    precision = integer_digits + 1 if magnitude >= 1000 else digits
    text = f"{x:.{min(precision, 15)}g}"
    if "e" in text:                                  # %g switched to exponent: write it out
        text = f"{x:.{max(0, precision - integer_digits)}f}"
    return text


def fmt_p(p: object) -> str:
    try:
        x = float(p)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(x):
        return "—"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def stars(p: object) -> str:
    try:
        x = float(p)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(x):
        return ""
    if x < 0.001:
        return "***"
    if x < 0.01:
        return "**"
    if x < 0.05:
        return "*"
    if x < 0.1:
        return "·"
    return ""


def fmt_percent(value: object) -> str:
    sign = "٪" if current_language.get() == "fa" else "%"
    return f"{value}{sign}"


def fmt_count(value: object) -> str:
    try:
        return f"{int(value):,}"  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return str(value)
