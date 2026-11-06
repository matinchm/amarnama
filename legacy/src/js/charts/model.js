/** Charts for regression results: coefficient (forest) plot and ROC curve. */
import { t } from '../i18n/index.js';
import { esc } from '../lib/html.js';
import { makeAxes, niceScale, svgChart, WIDTH } from './core.js';

/** Effects with confidence intervals. items: [{ label, estimate, lo, hi, p }]; significant ones are drawn in the primary color. */
export function forestPlot(items, xLabel) {
  const rowHeight = 28, left = 150;
  const height = items.length * rowHeight + 54;
  const range = niceScale(Math.min(...items.map((r) => r.lo), 0), Math.max(...items.map((r) => r.hi), 0), 4);
  const axes = makeAxes({ x: range, y: { lo: 0, hi: 1, ticks: [] }, height, left, top: 6, bottom: 44, xLabel });

  let svg = '';
  for (const t of range.ticks) svg += `<line class="grid" x1="${axes.sx(t)}" x2="${axes.sx(t)}" y1="${axes.top}" y2="${height - axes.bottom}"/>`;
  svg += `<line x1="${axes.sx(0)}" x2="${axes.sx(0)}" y1="${axes.top}" y2="${height - axes.bottom}" class="reference"/>${axes.svg}`;
  items.forEach((r, i) => {
    const y = axes.top + i * rowHeight + rowHeight / 2;
    const color = r.p < 0.05 ? 'hsl(var(--primary))' : 'hsl(var(--muted-foreground))';
    svg += `<text class="label" x="${left - 8}" y="${y + 4}" text-anchor="end">${esc(r.label.slice(0, 24))}</text>`;
    svg += `<line x1="${axes.sx(r.lo)}" x2="${axes.sx(r.hi)}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="2.4" stroke-linecap="round"/>`;
    svg += `<circle cx="${axes.sx(r.estimate)}" cy="${y}" r="5" fill="${color}"/>`;
  });
  return svgChart(WIDTH, height, svg, t('chart.coefficients'));
}

/** ROC curve with the chance diagonal. points: [[fpr, tpr], ...] */
export function rocChart(points) {
  const unit = { lo: 0, hi: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
  const axes = makeAxes({ x: unit, y: unit, xLabel: t('chart.fpr'), yLabel: t('chart.tpr'), formatX: String, formatY: String });
  const path = points.map(([x, y], i) => `${i ? 'L' : 'M'}${axes.sx(x).toFixed(1)} ${axes.sy(y).toFixed(1)}`).join('');
  const svg = `${axes.svg}<line x1="${axes.sx(0)}" y1="${axes.sy(0)}" x2="${axes.sx(1)}" y2="${axes.sy(1)}" class="reference"/>`
    + `<path d="${path}L${axes.sx(1)} ${axes.sy(0)}L${axes.sx(0)} ${axes.sy(0)}Z" fill="hsl(var(--primary))" opacity=".12"/>`
    + `<path d="${path}" fill="none" stroke="hsl(var(--primary))" stroke-width="2.4"/>`;
  return svgChart(axes.width, axes.height, svg, t('chart.roc'));
}
