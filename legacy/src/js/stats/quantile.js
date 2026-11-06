/** Quantile regression (e.g. the median) by iteratively reweighted least squares, with bootstrap standard errors. */
import { seededRandom } from '../lib/random.js';
import { sd } from './descriptive.js';
import { fitOls } from './ols.js';
import { gram, invertSPD, scaleColumns, withIntercept } from './linalg.js';

const MAX_BOOTSTRAP_RUNS = 100;
const BOOTSTRAP_ROWS = 5000;  // rows per resample for large samples
const check = (r, tau) => (r >= 0 ? tau * r : (tau - 1) * r);   // pinball loss

/** Coefficients minimizing Σ pinball(y − Xβ). Returns { beta, loss } or null if singular. */
function solveQuantile(y, predictors, tau) {
  const n = y.length;
  const { Z, scale } = scaleColumns(withIntercept(predictors));
  const k = Z.length;
  const start = fitOls(y, predictors);
  if (!start) return null;
  let coef = start.beta.map((b, j) => b * scale[j]);
  for (let iter = 0; iter < 200; iter++) {
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let fitted = 0;
      for (let j = 0; j < k; j++) fitted += Z[j][i] * coef[j];
      const r = y[i] - fitted;
      w[i] = (r >= 0 ? tau : 1 - tau) / Math.max(Math.abs(r), 1e-6);
    }
    const inv = invertSPD(gram(Z, w));
    if (!inv) return null;
    const zty = Z.map((col) => { let q = 0; for (let i = 0; i < n; i++) q += col[i] * w[i] * y[i]; return q; });
    const next = inv.map((row) => row.reduce((q, v, c) => q + v * zty[c], 0));
    const change = Math.max(...next.map((v, j) => Math.abs(v - coef[j])));
    coef = next;
    if (change < 1e-7) break;
  }
  let loss = 0;
  for (let i = 0; i < n; i++) {
    let fitted = 0;
    for (let j = 0; j < k; j++) fitted += Z[j][i] * coef[j];
    loss += check(y[i] - fitted, tau);
  }
  return { beta: coef.map((v, j) => v / scale[j]), loss };
}

/** Quantile regression at quantile `tau` (0.5 = median regression). */
export function fitQuantile(y, predictors, tau) {
  const n = y.length;
  const fit = solveQuantile(y, predictors, tau);
  if (!fit) return null;

  // Bootstrap pairs for standard errors. Large samples use an m-out-of-n bootstrap (m rows per resample,
  // standard errors rescaled by sqrt(m/n)), which keeps the cost bounded without changing the estimand.
  const random = seededRandom(12345);
  const draws = fit.beta.map(() => []);
  const m = Math.min(n, BOOTSTRAP_ROWS);
  const runs = m < n ? MAX_BOOTSTRAP_RUNS / 2 : MAX_BOOTSTRAP_RUNS;
  for (let b = 0; b < runs; b++) {
    const pick = Array.from({ length: m }, () => Math.floor(random() * n));
    const sample = solveQuantile(Float64Array.from(pick, (i) => y[i]), predictors.map((x) => Float64Array.from(pick, (i) => x[i])), tau);
    if (sample) sample.beta.forEach((v, j) => draws[j].push(v));
  }
  const se = draws.map((d) => (d.length > 5 ? sd(d) * Math.sqrt(m / n) : NaN));

  const sorted = Float64Array.from(y).sort();
  const q = sorted[Math.min(n - 1, Math.max(0, Math.round(tau * (n - 1))))];
  const nullLoss = y.reduce((s, v) => s + check(v - q, tau), 0);
  return { beta: fit.beta, se, pseudoR2: 1 - fit.loss / nullLoss, n, k: fit.beta.length, bootstrapRuns: runs };
}
