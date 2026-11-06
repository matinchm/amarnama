/** Number and text formatting helpers shared by every page. */
import { getLanguage } from '../i18n/index.js';

/**
 * Statistics: `digits` significant digits, but never fewer than the integer part needs
 * (AIC 2263.9, not 2,264 or 2.26e3). No thousands separators — counts such as N use toLocaleString.
 * Very small or very large magnitudes use scientific notation.
 */
export function fmt(x, digits = 4) {
  if (x == null || !Number.isFinite(x)) return '—';
  const abs = Math.abs(x);
  if (abs === 0) return '0';
  if (abs < 1e-4 || abs >= 1e9) return x.toExponential(2);
  const integerDigits = Math.max(1, Math.floor(Math.log10(abs)) + 1);
  const precision = abs >= 1000 ? integerDigits + 1 : digits;
  return String(parseFloat(x.toPrecision(Math.min(precision, 15))));
}

/** p-value: "<0.001" below the display floor. */
export function fmtP(p) {
  if (p == null || !Number.isFinite(p)) return '—';
  return p < 0.001 ? '<0.001' : p.toFixed(3);
}

/** Significance stars used in regression tables. */
export function stars(p) {
  if (p < 0.001) return '***';
  if (p < 0.01) return '**';
  if (p < 0.05) return '*';
  if (p < 0.1) return '·';
  return '';
}

/** "42%" in English, "۴۲٪"-style sign in Persian (digits stay Latin). */
export const fmtPercent = (value) => `${value}${getLanguage() === 'fa' ? '٪' : '%'}`;

/** Whole-number percentage of part in total. */
export function pct(part, total) {
  return total ? Math.round((part / total) * 100) : 0;
}
