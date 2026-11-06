/** Ordinary least squares with classical, HC1-robust or cluster-robust (CR1) standard errors. */
import { mean } from './descriptive.js';
import { gram, invertSPD, scaleColumns, withIntercept } from './linalg.js';

const multiply = (P, Q) => P.map((row) => Float64Array.from({ length: Q.length }, (_, c) => {
  let q = 0;
  for (let m = 0; m < Q.length; m++) q += row[m] * Q[m][c];
  return q;
}));

/** inv · meat · inv, converted back to the original (unscaled) coefficient units and multiplied by `factor`. */
function sandwich(inv, meat, scale, factor) {
  return multiply(multiply(inv, meat), inv).map((row, a) => Array.from(row, (v, b) => (v / (scale[a] * scale[b])) * factor));
}

/** HC1 heteroskedasticity-robust covariance. */
export function robustCovariance(Z, inv, resid, scale, n, df) {
  const k = Z.length;
  const meat = Array.from({ length: k }, () => new Float64Array(k));
  for (let a = 0; a < k; a++) {
    for (let b = a; b < k; b++) {
      let q = 0;
      for (let i = 0; i < n; i++) q += resid[i] * resid[i] * Z[a][i] * Z[b][i];
      meat[a][b] = meat[b][a] = q;
    }
  }
  return sandwich(inv, meat, scale, n / df);
}

/**
 * Cluster-robust covariance (CR1, as in Stata): scores are summed within each cluster.
 * @param {Int32Array} groups  cluster index per row; `clusterCount` = number of clusters
 */
export function clusterCovariance(Z, inv, resid, scale, groups, clusterCount) {
  const k = Z.length, n = resid.length;
  const scores = Array.from({ length: clusterCount }, () => new Float64Array(k));
  for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) scores[groups[i]][j] += Z[j][i] * resid[i];
  const meat = Array.from({ length: k }, () => new Float64Array(k));
  for (const s of scores) for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) meat[a][b] += s[a] * s[b];
  const correction = (clusterCount / (clusterCount - 1)) * ((n - 1) / Math.max(n - k, 1));
  return sandwich(inv, meat, scale, correction);
}

/**
 * Fit y = Xβ + ε (intercept added automatically).
 * @param {Float64Array} y
 * @param {Float64Array[]} predictors  columns without the intercept
 * @param {{ robust?: boolean, clusters?: { groups: Int32Array, count: number } }} [options]
 * @returns null when X'X is singular
 */
export function fitOls(y, predictors, { robust = false, clusters = null } = {}) {
  const n = y.length;
  const { Z, scale } = scaleColumns(withIntercept(predictors));
  const k = Z.length;
  const inv = invertSPD(gram(Z));
  if (!inv) return null;

  const zty = Z.map((col) => { let q = 0; for (let i = 0; i < n; i++) q += col[i] * y[i]; return q; });
  const betaScaled = inv.map((row) => row.reduce((q, v, c) => q + v * zty[c], 0));
  const beta = betaScaled.map((v, j) => v / scale[j]);

  const fitted = new Float64Array(n), resid = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let q = 0;
    for (let j = 0; j < k; j++) q += Z[j][i] * betaScaled[j];
    fitted[i] = q;
    resid[i] = y[i] - q;
  }
  let sse = 0, sst = 0;
  const yMean = mean(y);
  for (let i = 0; i < n; i++) { sse += resid[i] ** 2; sst += (y[i] - yMean) ** 2; }

  const df = n - k, sigma2 = sse / df;
  let cov;
  if (clusters) cov = clusterCovariance(Z, inv, resid, scale, clusters.groups, clusters.count);
  else if (robust) cov = robustCovariance(Z, inv, resid, scale, n, df);
  else cov = inv.map((row, a) => Array.from(row, (v, b) => (sigma2 * v) / (scale[a] * scale[b])));
  const se = beta.map((_, j) => Math.sqrt(Math.max(cov[j][j], 0)));

  // Gaussian log-likelihood at the ML variance, for AIC/BIC
  const logLik = -0.5 * n * (Math.log(2 * Math.PI) + Math.log(sse / n) + 1);
  return { beta, se, cov, fitted, resid, sse, sst, df, n, k, sigma2, logLik, r2: sst > 0 ? 1 - sse / sst : NaN };
}

/** Breusch–Pagan (Koenker) LM statistic: n·R² from regressing squared residuals on the predictors. */
export function breuschPagan(resid, predictors) {
  const aux = fitOls(resid.map((e) => e * e), predictors);
  if (!aux || !Number.isFinite(aux.r2)) return null;
  return { lm: resid.length * aux.r2, df: predictors.length };
}
