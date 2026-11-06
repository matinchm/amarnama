/**
 * Shared SVG chart plumbing: nice tick scales, axes and the <svg> wrapper.
 * Charts are drawn left-to-right inside a fixed viewBox and scale with their container.
 * All colors come from CSS variables so charts follow the light/dark theme.
 */
import { esc } from '../lib/html.js';

export const WIDTH = 520;

/** Categorical series color (cycles through six theme colors). */
export const seriesColor = (i) => `hsl(var(--chart-${(i % 6) + 1}))`;

/** "Nice" axis range and tick positions covering [min, max]. */
export function niceScale(min, max, count = 5) {
  if (!(max > min)) { min -= 1; max += 1; }
  const rough = (max - min) / count;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const ratio = rough / magnitude;
  const step = (ratio < 1.5 ? 1 : ratio < 3 ? 2 : ratio < 7 ? 5 : 10) * magnitude;
  const lo = Math.floor(min / step + 1e-9) * step;
  const hi = Math.ceil(max / step - 1e-9) * step;
  const ticks = [];
  for (let v = lo; v <= hi + step * 1e-6; v += step) ticks.push(+v.toPrecision(12));
  return { lo, hi, ticks };
}

/** Short tick label: 12k, 1.5M, 0.25. */
export function tickLabel(v) {
  const abs = Math.abs(v);
  if (abs >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (abs >= 1e4) return `${(v / 1e3).toFixed(0)}k`;
  return String(+v.toPrecision(4));
}

/**
 * Cartesian axes with grid lines on y and tick labels on both axes.
 * Returns scale functions (sx, sy), the SVG for the axes and the plot margins.
 */
export function makeAxes({ x, y, width = WIDTH, height = 300, left = 50, right = 14, top = 10, bottom = 42, xLabel, yLabel, xTicks = true, formatX = tickLabel, formatY = tickLabel }) {
  const sx = (v) => left + ((v - x.lo) / (x.hi - x.lo || 1)) * (width - left - right);
  const sy = (v) => height - bottom - ((v - y.lo) / (y.hi - y.lo || 1)) * (height - top - bottom);
  let svg = '';
  for (const t of y.ticks) {
    svg += `<line class="grid" x1="${left}" x2="${width - right}" y1="${sy(t)}" y2="${sy(t)}"/>`;
    svg += `<text class="tick" x="${left - 6}" y="${sy(t) + 3.5}" text-anchor="end">${formatY(t)}</text>`;
  }
  if (xTicks) for (const t of x.ticks) svg += `<text class="tick" x="${sx(t)}" y="${height - bottom + 16}" text-anchor="middle">${formatX(t)}</text>`;
  svg += `<line class="axis" x1="${left}" x2="${width - right}" y1="${height - bottom}" y2="${height - bottom}"/>`;
  if (xLabel) svg += `<text class="axis-title" x="${(left + width - right) / 2}" y="${height - 6}" text-anchor="middle">${esc(xLabel)}</text>`;
  if (yLabel) svg += `<text class="axis-title" transform="translate(12 ${(top + height - bottom) / 2}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>`;
  return { sx, sy, svg, width, height, left, right, top, bottom };
}

/** Wrap drawing commands in an accessible, responsive <svg>. */
export const svgChart = (width, height, content, label) =>
  `<svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label)}">${content}</svg>`;

/** Color legend for categorical series. */
export const legend = (items) =>
  `<div class="legend">${items.map((label, i) => `<span><i style="background:${seriesColor(i)}"></i><bdi>${esc(label)}</bdi></span>`).join('')}</div>`;
