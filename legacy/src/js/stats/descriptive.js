/** Descriptive statistics and correlation. */
import { tP } from './distributions.js';

export function sum(values) {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i];
  return total;
}

export const mean = (values) => sum(values) / values.length;

export function variance(values) {
  const m = mean(values);
  let ss = 0;
  for (let i = 0; i < values.length; i++) ss += (values[i] - m) ** 2;
  return ss / (values.length - 1);
}

export const sd = (values) => Math.sqrt(variance(values));

/** Quantile of an already sorted array (linear interpolation). */
export function quantile(sorted, q) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** Min and max without spreading the array (spreading very large arrays overflows the call stack). */
export function extent(values) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (values[i] < lo) lo = values[i];
    if (values[i] > hi) hi = values[i];
  }
  return [lo, hi];
}

/** Keep only finite numbers (drops NaN used for missing values). */
export function finite(values) {
  const out = [];
  for (let i = 0; i < values.length; i++) if (Number.isFinite(values[i])) out.push(values[i]);
  return out;
}

/** Summary statistics of a numeric array; null when it has no valid values. */
export function describe(values) {
  const v = finite(values);
  const n = v.length;
  if (!n) return null;
  const sorted = Float64Array.from(v).sort();
  const m = mean(v);
  const s = n > 1 ? sd(v) : 0;
  let skew = 0;
  if (s > 0 && n > 2) {
    for (const x of v) skew += ((x - m) / s) ** 3;
    skew = (skew * n) / ((n - 1) * (n - 2));
  }
  return {
    n, mean: m, sd: s, skew, sorted,
    min: sorted[0], q1: quantile(sorted, 0.25), median: quantile(sorted, 0.5),
    q3: quantile(sorted, 0.75), max: sorted[n - 1],
  };
}

/** Average ranks (ties share the mean rank). */
export function ranks(values) {
  const order = values.map((_, i) => i).sort((i, j) => values[i] - values[j]);
  const out = new Array(values.length);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && values[order[j + 1]] === values[order[i]]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) out[order[k]] = avg;
    i = j + 1;
  }
  return out;
}

/** Pearson correlation on pairwise-complete observations, with its simple-regression line. */
export function pearson(x, y) {
  const pairs = [];
  for (let i = 0; i < x.length; i++) if (Number.isFinite(x[i]) && Number.isFinite(y[i])) pairs.push(i);
  const n = pairs.length;
  if (n < 3) return { n, r: NaN, p: NaN };
  let sx = 0, sy = 0;
  for (const i of pairs) { sx += x[i]; sy += y[i]; }
  const mx = sx / n, my = sy / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (const i of pairs) {
    const dx = x[i] - mx, dy = y[i] - my;
    sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
  }
  if (sxx === 0 || syy === 0) return { n, r: NaN, p: NaN };
  const r = Math.max(-1, Math.min(1, sxy / Math.sqrt(sxx * syy)));
  const t = r * Math.sqrt((n - 2) / Math.max(1e-16, 1 - r * r));
  return { n, r, p: Math.abs(r) >= 1 ? 0 : tP(t, n - 2), slope: sxy / sxx, intercept: my - (sxy / sxx) * mx };
}
