/** Probability distributions needed for p-values and confidence intervals. */

const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012,
  9.9843695780195716e-6, 1.5056327351493116e-7,
];

/** log Γ(x) via the Lanczos approximation. */
export function logGamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - logGamma(1 - x);
  x -= 1;
  let a = LANCZOS[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Continued fraction for the incomplete beta function. */
function betaContinuedFraction(a, b, x) {
  const TINY = 1e-300;
  const qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 300; m++) {
    const m2 = 2 * m;
    let step = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + step * d; if (Math.abs(d) < TINY) d = TINY;
    c = 1 + step / c; if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d; h *= d * c;
    step = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + step * d; if (Math.abs(d) < TINY) d = TINY;
    c = 1 + step / c; if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < 3e-15) break;
  }
  return h;
}

/** Regularized incomplete beta function I_x(a, b). */
export function incompleteBeta(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2)
    ? (front * betaContinuedFraction(a, b, x)) / a
    : 1 - (front * betaContinuedFraction(b, a, 1 - x)) / b;
}

/** Upper regularized incomplete gamma function Q(a, x). */
export function upperGamma(a, x) {
  if (x <= 0) return 1;
  const prefix = Math.exp(-x + a * Math.log(x) - logGamma(a));
  if (x < a + 1) {
    let term = 1 / a, total = term, ap = a;
    for (let n = 0; n < 1000; n++) {
      ap++; term *= x / ap; total += term;
      if (Math.abs(term) < Math.abs(total) * 1e-15) break;
    }
    return Math.max(0, 1 - total * prefix);
  }
  let b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (let i = 1; i < 1000; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < 1e-15) break;
  }
  return prefix * h;
}

/** Two-sided p-value for a standard normal z statistic. */
export const normalP = (z) => upperGamma(0.5, (z * z) / 2);

const SQRT_2PI = Math.sqrt(2 * Math.PI);

/** Standard normal density. */
export const normalPdf = (z) => Math.exp(-0.5 * z * z) / SQRT_2PI;

/** Standard normal cumulative distribution. */
export function normalCdf(z) {
  const tail = normalP(Math.abs(z)) / 2;
  return z >= 0 ? 1 - tail : tail;
}

/** Two-sided p-value for a t statistic. */
export const tP = (t, df) => (Number.isFinite(t) ? incompleteBeta(df / (df + t * t), df / 2, 0.5) : 0);

/** Upper-tail p-value for an F statistic. */
export const fP = (F, df1, df2) => (F <= 0 ? 1 : incompleteBeta(df2 / (df2 + df1 * F), df2 / 2, df1 / 2));

/** Upper-tail p-value for a chi-square statistic. */
export const chiP = (x, df) => upperGamma(df / 2, x / 2);

/** Two-sided critical t value (bisection on the p-value). */
export function tCritical(df, alpha = 0.05) {
  let lo = 0, hi = 2000;
  for (let i = 0; i < 100; i++) {
    const mid = (lo + hi) / 2;
    if (tP(mid, df) > alpha) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}
