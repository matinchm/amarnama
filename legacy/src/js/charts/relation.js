/** Charts for relationships: scatter plot (with optional fit/reference lines) and stacked percentage bars. */
import { t } from '../i18n/index.js';
import { esc } from '../lib/html.js';
import { pct } from '../lib/format.js';
import { extent } from '../stats/descriptive.js';
import { legend, makeAxes, niceScale, seriesColor, svgChart, WIDTH } from './core.js';

const MAX_POINTS = 1200;

/**
 * @param {number[]} xs
 * @param {number[]} ys
 * @param {{ xLabel?, yLabel?, fit?: {slope, intercept}, diagonal?: boolean, zeroLine?: boolean }} options
 */
export function scatterPlot(xs, ys, { xLabel, yLabel, fit, diagonal, zeroLine } = {}) {
  const stride = Math.max(1, Math.ceil(xs.length / MAX_POINTS));   // thin very large samples
  const xRange = niceScale(...extent(xs));
  const yRange = niceScale(...extent(ys));
  const axes = makeAxes({ x: xRange, y: yRange, xLabel, yLabel, left: 54 });
  let svg = axes.svg;

  if (diagonal) {
    const lo = Math.max(xRange.lo, yRange.lo), hi = Math.min(xRange.hi, yRange.hi);
    svg += `<line x1="${axes.sx(lo)}" y1="${axes.sy(lo)}" x2="${axes.sx(hi)}" y2="${axes.sy(hi)}" class="reference"/>`;
  }
  if (zeroLine) svg += `<line x1="${axes.left}" x2="${axes.width - axes.right}" y1="${axes.sy(0)}" y2="${axes.sy(0)}" class="reference"/>`;
  for (let i = 0; i < xs.length; i += stride) {
    svg += `<circle cx="${axes.sx(xs[i]).toFixed(1)}" cy="${axes.sy(ys[i]).toFixed(1)}" r="2.6" fill="hsl(var(--primary))" opacity=".4"/>`;
  }
  if (fit) {
    const clampY = (y) => Math.max(axes.top, Math.min(axes.height - axes.bottom, y));
    svg += `<line x1="${axes.sx(xRange.lo)}" y1="${clampY(axes.sy(fit.slope * xRange.lo + fit.intercept))}" x2="${axes.sx(xRange.hi)}" y2="${clampY(axes.sy(fit.slope * xRange.hi + fit.intercept))}" stroke="hsl(var(--chart-3))" stroke-width="2.4" stroke-linecap="round"/>`;
  }
  return svgChart(axes.width, axes.height, svg, t('chart.scatter'));
}

/** 100%-stacked bars from a chi-square result: one bar per row level, segments per column level. */
export function stackedBars(result) {
  const rowHeight = 30, labelWidth = 110;
  let svg = '';
  result.rowLevels.forEach((rowLevel, i) => {
    const r = result.rIdx[i], total = result.rowTotals[r], y = 4 + i * rowHeight;
    svg += `<text class="label" x="${labelWidth - 8}" y="${y + 18}" text-anchor="end">${esc(String(rowLevel).slice(0, 16))}</text>`;
    let x = labelWidth;
    result.colLevels.forEach((colLevel, j) => {
      const count = result.observed[r][result.cIdx[j]];
      const w = ((WIDTH - labelWidth - 10) * count) / total;
      if (!w) return;
      svg += `<rect x="${x}" y="${y + 3}" width="${w}" height="${rowHeight - 8}" fill="${seriesColor(j)}" opacity=".9"><title>${esc(rowLevel)} / ${esc(colLevel)}: ${count} (${pct(count, total)}%)</title></rect>`;
      if (w > 34) svg += `<text class="tick on-color" x="${x + w / 2}" y="${y + 18}" text-anchor="middle">${pct(count, total)}%</text>`;
      x += w;
    });
  });
  return svgChart(WIDTH, result.rowLevels.length * rowHeight + 10, svg, t('chart.stacked')) + legend(result.colLevels);
}
