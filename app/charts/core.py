"""SVG chart plumbing: nice tick scales, axes and the <svg> wrapper.
Charts are drawn left-to-right in a fixed viewBox and scale with their container;
colours come from CSS variables, so charts follow the theme."""

import math
from dataclasses import dataclass

from markupsafe import Markup

from app.core.html import esc

WIDTH = 520


def series_color(i: int) -> str:
    return f"hsl(var(--chart-{i % 6 + 1}))"


@dataclass
class Scale:
    lo: float
    hi: float
    ticks: list[float]


def nice_scale(lo: float, hi: float, count: int = 5) -> Scale:
    if not hi > lo:
        lo, hi = lo - 1, hi + 1
    rough = (hi - lo) / count
    magnitude = 10 ** math.floor(math.log10(rough))
    ratio = rough / magnitude
    step = (1 if ratio < 1.5 else 2 if ratio < 3 else 5 if ratio < 7 else 10) * magnitude
    start = math.floor(lo / step + 1e-9) * step
    end = math.ceil(hi / step - 1e-9) * step
    ticks, value = [], start
    while value <= end + step * 1e-6:
        ticks.append(float(f"{value:.12g}"))
        value += step
    return Scale(start, end, ticks)


def tick_label(v: float) -> str:
    magnitude = abs(v)
    if magnitude >= 1e6:
        return f"{v / 1e6:.1f}M"
    if magnitude >= 1e4:
        return f"{v / 1e3:.0f}k"
    return f"{v:.4g}"


@dataclass
class Axes:
    sx: object
    sy: object
    svg: str
    width: int
    height: int
    left: int
    right: int
    top: int
    bottom: int


def make_axes(x: Scale, y: Scale, *, width: int = WIDTH, height: int = 300, left: int = 50, right: int = 14, top: int = 10,
              bottom: int = 42, x_label: str = "", y_label: str = "", x_ticks: bool = True, format_x=tick_label, format_y=tick_label) -> Axes:
    def sx(v: float) -> float:
        return left + (v - x.lo) / ((x.hi - x.lo) or 1) * (width - left - right)

    def sy(v: float) -> float:
        return height - bottom - (v - y.lo) / ((y.hi - y.lo) or 1) * (height - top - bottom)

    parts = []
    for tick in y.ticks:
        parts.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{sy(tick):.1f}" y2="{sy(tick):.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 6}" y="{sy(tick) + 3.5:.1f}" text-anchor="end">{format_y(tick)}</text>')
    if x_ticks:
        for tick in x.ticks:
            parts.append(f'<text class="tick" x="{sx(tick):.1f}" y="{height - bottom + 16}" text-anchor="middle">{format_x(tick)}</text>')
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{height - bottom}" y2="{height - bottom}"/>')
    if x_label:
        parts.append(f'<text class="axis-title" x="{(left + width - right) / 2}" y="{height - 6}" text-anchor="middle">{esc(x_label)}</text>')
    if y_label:
        parts.append(f'<text class="axis-title" transform="translate(12 {(top + height - bottom) / 2}) rotate(-90)" text-anchor="middle">{esc(y_label)}</text>')
    return Axes(sx, sy, "".join(parts), width, height, left, right, top, bottom)


def svg_chart(width: int, height: int, content: str, label: str) -> Markup:
    return Markup(f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(label)}">{content}</svg>')


def legend(items: list[str]) -> Markup:
    spans = "".join(f'<span><i style="background:{series_color(i)}"></i><bdi>{esc(label)}</bdi></span>' for i, label in enumerate(items))
    return Markup(f'<div class="legend">{spans}</div>')
