/** Charts for one variable (histogram, bars) and for a numeric variable across groups (box plot). */
import { t } from '../i18n/index.js';
import { esc } from '../lib/html.js';
import { describe, extent, finite } from '../stats/descriptive.js';
import { makeAxes, niceScale, seriesColor, svgChart, WIDTH } from './core.js';

/** Histogram with a dashed line at the mean. `mini` draws a small label-free version for cards. */
export function histogram(values, xLabel = '', { mini = false } = {}) {
  const v = finite(values);
  if (v.length < 2) return '';
  const stats = describe(v);
  const bins = Math.max(6, Math.min(28, Math.ceil(Math.log2(v.length)) + 2));
  const lo = stats.min, hi = stats.max === stats.min ? stats.min + 1 : stats.max;
  const width = (hi - lo) / bins;
  const counts = new Array(bins).fill(0);
  for (const x of v) counts[Math.min(bins - 1, Math.floor((x - lo) / width))]++;

  const axes = makeAxes({
    x: niceScale(lo, hi), y: niceScale(0, Math.max(...counts) * 1.05, 4), xLabel: mini ? '' : xLabel,
    width: mini ? 230 : WIDTH, height: mini ? 70 : 240, left: mini ? 4 : 50, bottom: mini ? 4 : 42,
    xTicks: !mini, formatY: mini ? () => '' : undefined,
  });
  let svg = mini ? '' : axes.svg;
  counts.forEach((c, i) => {
    const x0 = axes.sx(lo + i * width), x1 = axes.sx(lo + (i + 1) * width);
    svg += `<rect x="${x0 + 0.6}" y="${axes.sy(c)}" width="${Math.max(1, x1 - x0 - 1.2)}" height="${axes.sy(0) - axes.sy(c)}" rx="1.5" fill="hsl(var(--primary))" opacity=".85"/>`;
  });
  if (!mini) {
    const mx = axes.sx(stats.mean);
    svg += `<line x1="${mx}" x2="${mx}" y1="${axes.top}" y2="${axes.sy(0)}" stroke="hsl(var(--chart-3))" stroke-width="1.6" stroke-dasharray="4 3"/>`;
    svg += `<text class="mean-label" x="${mx + 4}" y="${axes.top + 8}">${t('chart.mean')}</text>`;
  }
  return svgChart(axes.width, axes.height, svg, t('chart.histogram', { name: xLabel }));
}

/** Horizontal bars. items: [{ label, value, text?, color? }] */
export function barChart(items, { labelWidth = 120, max = 12, width = WIDTH } = {}) {
  const rows = items.slice(0, max);
  const peak = Math.max(...rows.map((r) => r.value));
  const rowHeight = 24;
  let svg = '';
  rows.forEach((r, i) => {
    const y = 4 + i * rowHeight;
    const w = ((width - labelWidth - 70) * r.value) / peak;
    svg += `<text class="label" x="${labelWidth - 8}" y="${y + 16}" text-anchor="end">${esc(String(r.label).slice(0, 18))}</text>`;
    svg += `<rect x="${labelWidth}" y="${y + 3}" width="${Math.max(2, w)}" height="${rowHeight - 8}" rx="3" fill="${r.color ?? 'hsl(var(--primary))'}" opacity=".9"/>`;
    svg += `<text class="tick" x="${labelWidth + w + 6}" y="${y + 16}">${r.text ?? r.value}</text>`;
  });
  return svgChart(width, rows.length * rowHeight + 8, svg, t('chart.bars'));
}

/** Small bar preview used on variable cards (top 5 categories). */
export function miniBars(items) {
  const rows = items.slice(0, 5);
  const peak = Math.max(...rows.map((r) => r.value));
  const svg = rows.map((r, i) => `<rect x="0" y="${i * 13 + 1}" width="${Math.max(2, (200 * r.value) / peak)}" height="9" rx="2" fill="hsl(var(--chart-2))" opacity=".85"/>`).join('');
  return svgChart(230, rows.length * 13 + 2, svg, t('chart.categories'));
}

/** Box plot per group; line = median, diamond = mean, circles = outliers. groups: [{ level, n, values }] */
export function boxPlot(groups, yLabel = '') {
  const shown = groups.slice(0, 10);
  const all = shown.flatMap((g) => g.values);
  const axes = makeAxes({ x: { lo: 0, hi: 1, ticks: [] }, y: niceScale(...extent(all)), xTicks: false, yLabel, left: 54, bottom: 48 });
  const slot = (axes.width - axes.left - axes.right) / shown.length;
  let svg = axes.svg;
  shown.forEach((g, i) => {
    const d = describe(g.values);
    const cx = axes.left + slot * (i + 0.5), half = Math.min(34, slot * 0.3);
    const iqr = d.q3 - d.q1;
    const whiskerLow = d.sorted.find((v) => v >= d.q1 - 1.5 * iqr);
    const whiskerHigh = [...d.sorted].reverse().find((v) => v <= d.q3 + 1.5 * iqr);
    const color = seriesColor(i);
    svg += `<line x1="${cx}" x2="${cx}" y1="${axes.sy(whiskerLow)}" y2="${axes.sy(whiskerHigh)}" stroke="${color}" stroke-width="1.6"/>`;
    svg += `<rect x="${cx - half}" y="${axes.sy(d.q3)}" width="${half * 2}" height="${Math.max(1, axes.sy(d.q1) - axes.sy(d.q3))}" rx="3" fill="${color}" fill-opacity=".25" stroke="${color}" stroke-width="1.6"/>`;
    svg += `<line x1="${cx - half}" x2="${cx + half}" y1="${axes.sy(d.median)}" y2="${axes.sy(d.median)}" stroke="${color}" stroke-width="2.6"/>`;
    for (const v of d.sorted.filter((x) => x < whiskerLow || x > whiskerHigh).slice(0, 30)) {
      svg += `<circle cx="${cx}" cy="${axes.sy(v)}" r="2.4" fill="none" stroke="${color}"/>`;
    }
    svg += `<path d="M${cx} ${axes.sy(d.mean) - 5}l5 5-5 5-5-5z" fill="hsl(var(--foreground))"/>`;
    svg += `<text class="label" x="${cx}" y="${axes.height - axes.bottom + 18}" text-anchor="middle">${esc(String(g.level).slice(0, 12))}</text>`;
    svg += `<text class="tick" x="${cx}" y="${axes.height - axes.bottom + 32}" text-anchor="middle">n=${g.n}</text>`;
  });
  return svgChart(axes.width, axes.height, svg, t('chart.boxplot'));
}
