"""The charts: histogram, bars, box plot, scatter, stacked percentages, coefficient (forest) plot, ROC curve."""

import math

import numpy as np
from markupsafe import Markup

from app.charts.core import WIDTH, legend, make_axes, nice_scale, series_color, svg_chart
from app.core.html import esc
from app.core.i18n import t

MAX_POINTS = 1200


def histogram(values, x_label: str = "", *, mini: bool = False) -> Markup:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return Markup("")
    lo, hi = float(v.min()), float(v.max())
    hi = hi if hi > lo else lo + 1
    bins = max(6, min(28, math.ceil(math.log2(len(v))) + 2))
    counts, edges = np.histogram(v, bins=bins, range=(lo, hi))
    axes = make_axes(nice_scale(lo, hi), nice_scale(0, float(counts.max()) * 1.05, 4), x_label="" if mini else x_label,
                     width=230 if mini else WIDTH, height=70 if mini else 240, left=4 if mini else 50, bottom=4 if mini else 42,
                     x_ticks=not mini, format_y=(lambda _: "") if mini else (lambda y: f"{y:.4g}"))
    parts = [] if mini else [axes.svg]
    for c, a, b in zip(counts, edges[:-1], edges[1:], strict=True):
        x0, x1 = axes.sx(a), axes.sx(b)
        parts.append(f'<rect x="{x0 + 0.6:.1f}" y="{axes.sy(c):.1f}" width="{max(1, x1 - x0 - 1.2):.1f}" height="{axes.sy(0) - axes.sy(c):.1f}" rx="1.5" fill="hsl(var(--primary))" opacity=".85"/>')
    if not mini:
        mx = axes.sx(float(v.mean()))
        parts.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="{axes.top}" y2="{axes.sy(0):.1f}" stroke="hsl(var(--chart-3))" stroke-width="1.6" stroke-dasharray="4 3"/>')
        parts.append(f'<text class="mean-label" x="{mx + 4:.1f}" y="{axes.top + 8}">{esc(t("chart.mean"))}</text>')
    return svg_chart(axes.width, axes.height, "".join(parts), t("chart.histogram", name=x_label))


def bar_chart(items: list[dict], *, label_width: int = 120, limit: int = 12) -> Markup:
    """Horizontal bars. items: [{label, value, text?}]"""
    rows = items[:limit]
    if not rows:
        return Markup("")
    peak = max(r["value"] for r in rows) or 1
    row_height, parts = 24, []
    for i, r in enumerate(rows):
        y = 4 + i * row_height
        w = (WIDTH - label_width - 70) * r["value"] / peak
        parts.append(f'<text class="label" x="{label_width - 8}" y="{y + 16}" text-anchor="end">{esc(str(r["label"])[:18])}</text>')
        parts.append(f'<rect x="{label_width}" y="{y + 3}" width="{max(2, w):.1f}" height="{row_height - 8}" rx="3" fill="{series_color(i)}" opacity=".9"/>')
        parts.append(f'<text class="tick" x="{label_width + w + 6:.1f}" y="{y + 16}">{esc(r.get("text", r["value"]))}</text>')
    return svg_chart(WIDTH, len(rows) * row_height + 8, "".join(parts), t("chart.bars"))


def box_plot(groups: list[dict], y_label: str = "") -> Markup:
    """groups: [{level, n, mean, box: {q1, median, q3, low, high, min, max, outliers}}]"""
    shown = groups[:10]
    lo = min(g["box"]["min"] for g in shown)
    hi = max(g["box"]["max"] for g in shown)
    axes = make_axes(nice_scale(0, 1), nice_scale(lo, hi), x_ticks=False, y_label=y_label, left=54, bottom=48)
    slot = (axes.width - axes.left - axes.right) / len(shown)
    parts = [axes.svg]
    for i, g in enumerate(shown):
        b, color = g["box"], series_color(i)
        cx, half = axes.left + slot * (i + 0.5), min(34, slot * 0.3)
        parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{axes.sy(b["low"]):.1f}" y2="{axes.sy(b["high"]):.1f}" stroke="{color}" stroke-width="1.6"/>')
        parts.append(f'<rect x="{cx - half:.1f}" y="{axes.sy(b["q3"]):.1f}" width="{half * 2:.1f}" height="{max(1, axes.sy(b["q1"]) - axes.sy(b["q3"])):.1f}" rx="3" fill="{color}" fill-opacity=".25" stroke="{color}" stroke-width="1.6"/>')
        parts.append(f'<line x1="{cx - half:.1f}" x2="{cx + half:.1f}" y1="{axes.sy(b["median"]):.1f}" y2="{axes.sy(b["median"]):.1f}" stroke="{color}" stroke-width="2.6"/>')
        parts.extend(f'<circle cx="{cx:.1f}" cy="{axes.sy(v):.1f}" r="2.4" fill="none" stroke="{color}"/>' for v in b["outliers"])
        my = axes.sy(g["mean"])
        parts.append(f'<path d="M{cx:.1f} {my - 5:.1f}l5 5-5 5-5-5z" fill="hsl(var(--foreground))"/>')
        parts.append(f'<text class="label" x="{cx:.1f}" y="{axes.height - axes.bottom + 18}" text-anchor="middle">{esc(str(g["level"])[:12])}</text>')
        parts.append(f'<text class="tick" x="{cx:.1f}" y="{axes.height - axes.bottom + 32}" text-anchor="middle">n={g["n"]}</text>')
    return svg_chart(axes.width, axes.height, "".join(parts), t("chart.boxplot"))


def scatter_plot(xs, ys, *, x_label: str = "", y_label: str = "", fit: tuple[float, float] | None = None,
                 diagonal: bool = False, zero_line: bool = False) -> Markup:
    x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if len(x) < 2:
        return Markup("")
    step = max(1, math.ceil(len(x) / MAX_POINTS))
    xr, yr = nice_scale(float(x.min()), float(x.max())), nice_scale(float(y.min()), float(y.max()))
    axes = make_axes(xr, yr, x_label=x_label, y_label=y_label, left=54)
    parts = [axes.svg]
    if diagonal:
        lo, hi = max(xr.lo, yr.lo), min(xr.hi, yr.hi)
        parts.append(f'<line x1="{axes.sx(lo):.1f}" y1="{axes.sy(lo):.1f}" x2="{axes.sx(hi):.1f}" y2="{axes.sy(hi):.1f}" class="reference"/>')
    if zero_line:
        parts.append(f'<line x1="{axes.left}" x2="{axes.width - axes.right}" y1="{axes.sy(0):.1f}" y2="{axes.sy(0):.1f}" class="reference"/>')
    parts.extend(f'<circle cx="{axes.sx(a):.1f}" cy="{axes.sy(b):.1f}" r="2.6" fill="hsl(var(--primary))" opacity=".45"/>' for a, b in zip(x[::step], y[::step], strict=True))
    if fit:
        slope, intercept = fit

        def clamp(v: float) -> float:
            return max(axes.top, min(axes.height - axes.bottom, v))

        parts.append(f'<line x1="{axes.sx(xr.lo):.1f}" y1="{clamp(axes.sy(slope * xr.lo + intercept)):.1f}" x2="{axes.sx(xr.hi):.1f}" y2="{clamp(axes.sy(slope * xr.hi + intercept)):.1f}" stroke="hsl(var(--chart-3))" stroke-width="2.4" stroke-linecap="round"/>')
    return svg_chart(axes.width, axes.height, "".join(parts), t("chart.scatter"))


def stacked_bars(result: dict) -> Markup:
    """100%-stacked bars from a chi-square result."""
    row_height, label_width, parts = 30, 110, []
    for i, (row_level, counts) in enumerate(zip(result["row_levels"], result["observed"], strict=True)):
        total, y, x = sum(counts), 4 + i * row_height, label_width
        parts.append(f'<text class="label" x="{label_width - 8}" y="{y + 18}" text-anchor="end">{esc(str(row_level)[:16])}</text>')
        for j, (col_level, count) in enumerate(zip(result["col_levels"], counts, strict=True)):
            w = (WIDTH - label_width - 10) * count / total if total else 0
            if not w:
                continue
            share = round(100 * count / total)
            parts.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{w:.1f}" height="{row_height - 8}" fill="{series_color(j)}" opacity=".9"><title>{esc(row_level)} / {esc(col_level)}: {count} ({share}%)</title></rect>')
            if w > 34:
                parts.append(f'<text class="tick on-color" x="{x + w / 2:.1f}" y="{y + 18}" text-anchor="middle">{share}%</text>')
            x += w
    return svg_chart(WIDTH, len(result["row_levels"]) * row_height + 10, "".join(parts), t("chart.stacked")) + legend(result["col_levels"])


def forest_plot(items: list[dict], x_label: str) -> Markup:
    """Effects with intervals. items: [{label, estimate, lo, hi, p}]; significant ones in the primary colour."""
    if not items:
        return Markup("")
    row_height, left = 28, 150
    height = len(items) * row_height + 54
    scale = nice_scale(min(min(r["lo"] for r in items), 0), max(max(r["hi"] for r in items), 0), 4)
    axes = make_axes(scale, nice_scale(0, 1), height=height, left=left, top=6, bottom=44)   # scales only; grid drawn vertically below
    parts = [f'<line class="grid" x1="{axes.sx(tick):.1f}" x2="{axes.sx(tick):.1f}" y1="{axes.top}" y2="{height - axes.bottom}"/>' for tick in scale.ticks]
    parts.append(f'<line x1="{axes.sx(0):.1f}" x2="{axes.sx(0):.1f}" y1="{axes.top}" y2="{height - axes.bottom}" class="reference"/>')
    parts.append(f'<line class="axis" x1="{left}" x2="{WIDTH - 14}" y1="{height - axes.bottom}" y2="{height - axes.bottom}"/>')
    parts.extend(f'<text class="tick" x="{axes.sx(tick):.1f}" y="{height - axes.bottom + 16}" text-anchor="middle">{tick:.4g}</text>' for tick in scale.ticks)
    parts.append(f'<text class="axis-title" x="{(left + WIDTH - 14) / 2}" y="{height - 6}" text-anchor="middle">{esc(x_label)}</text>')
    for i, r in enumerate(items):
        y = axes.top + i * row_height + row_height / 2
        color = "hsl(var(--primary))" if r["p"] < 0.05 else "hsl(var(--muted-foreground))"
        parts.append(f'<text class="label" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{esc(r["label"][:24])}</text>')
        parts.append(f'<line x1="{axes.sx(r["lo"]):.1f}" x2="{axes.sx(r["hi"]):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2.4" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{axes.sx(r["estimate"]):.1f}" cy="{y:.1f}" r="5" fill="{color}"/>')
    return svg_chart(WIDTH, height, "".join(parts), t("chart.coefficients"))


def roc_chart(points: list[list[float]]) -> Markup:
    unit = nice_scale(0, 1, 4)
    axes = make_axes(unit, unit, x_label=t("chart.fpr"), y_label=t("chart.tpr"), format_x=lambda v: f"{v:g}", format_y=lambda v: f"{v:g}")
    path = "".join(f'{"L" if i else "M"}{axes.sx(a):.1f} {axes.sy(b):.1f}' for i, (a, b) in enumerate(points))
    content = (axes.svg + f'<line x1="{axes.sx(0):.1f}" y1="{axes.sy(0):.1f}" x2="{axes.sx(1):.1f}" y2="{axes.sy(1):.1f}" class="reference"/>'
               + f'<path d="{path}L{axes.sx(1):.1f} {axes.sy(0):.1f}L{axes.sx(0):.1f} {axes.sy(0):.1f}Z" fill="hsl(var(--primary))" opacity=".12"/>'
               + f'<path d="{path}" fill="none" stroke="hsl(var(--primary))" stroke-width="2.4"/>')
    return svg_chart(axes.width, axes.height, content, t("chart.roc"))
