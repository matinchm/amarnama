/**
 * Generalized linear models fitted by Fisher scoring (IRLS):
 *   logit, probit  — binary outcomes
 *   poisson        — counts
 *   negbin         — overdispersed counts (NB2; the dispersion α is estimated by profile likelihood)
 */
import { logGamma, normalCdf, normalPdf } from './distributions.js';
import { gram, invertSPD, scaleColumns, withIntercept } from './linalg.js';

const MAX_ITERATIONS = 60;
const clampEta = (eta, limit = 35) => Math.max(-limit, Math.min(limit, eta));

/** Link, variance and log-likelihood of each family. `alpha` is the NB dispersion. */
function familyOf(name, alpha = 0) {
  switch (name) {
    case 'logit': return {
      mu: (eta) => 1 / (1 + Math.exp(-clampEta(eta))),
      dmu: (_, mu) => Math.max(mu * (1 - mu), 1e-12),
      variance: (mu) => Math.max(mu * (1 - mu), 1e-12),
      logLik: (y, mu) => Math.log(Math.max(y ? mu : 1 - mu, 1e-300)),
    };
    case 'probit': return {
      mu: (eta) => Math.min(Math.max(normalCdf(clampEta(eta, 8)), 1e-12), 1 - 1e-12),
      dmu: (eta) => Math.max(normalPdf(clampEta(eta, 8)), 1e-12),
      variance: (mu) => mu * (1 - mu),
      logLik: (y, mu) => Math.log(Math.max(y ? mu : 1 - mu, 1e-300)),
    };
    case 'poisson': return {
      mu: (eta) => Math.exp(clampEta(eta, 30)),
      dmu: (_, mu) => Math.max(mu, 1e-12),
      variance: (mu) => Math.max(mu, 1e-12),
      logLik: (y, mu) => y * Math.log(Math.max(mu, 1e-300)) - mu - logGamma(y + 1),
    };
    case 'negbin': {
      const r = 1 / alpha;
      return {
        mu: (eta) => Math.exp(clampEta(eta, 30)),
        dmu: (_, mu) => Math.max(mu, 1e-12),
        variance: (mu) => Math.max(mu + alpha * mu * mu, 1e-12),
        logLik: (y, mu) => logGamma(y + r) - logGamma(r) - logGamma(y + 1)
          + y * Math.log(Math.max((alpha * mu) / (1 + alpha * mu), 1e-300)) - r * Math.log(1 + alpha * mu),
      };
    }
    default: throw new Error(`unknown GLM family: ${name}`);
  }
}

/** Huber–White sandwich: inv(I) · Σ sᵢsᵢ' · inv(I), with the small-sample factor n/(n−1) used by Stata. */
function sandwichCovariance(Z, inv, scale, y, mu, eta, family) {
  const k = Z.length, n = y.length;
  const meat = Array.from({ length: k }, () => new Float64Array(k));
  const s = new Float64Array(k);
  for (let i = 0; i < n; i++) {
    const d = family.dmu(eta[i], mu[i]);
    const u = (d * (y[i] - mu[i])) / family.variance(mu[i]);   // score contribution per unit of Z
    for (let a = 0; a < k; a++) s[a] = Z[a][i] * u;
    for (let a = 0; a < k; a++) for (let b = a; b < k; b++) meat[a][b] += s[a] * s[b];
  }
  for (let a = 0; a < k; a++) for (let b = 0; b < a; b++) meat[a][b] = meat[b][a];
  const left = inv.map((row) => Float64Array.from({ length: k }, (_, c) => row.reduce((q, v, m) => q + v * meat[m][c], 0)));
  const full = left.map((row) => Float64Array.from({ length: k }, (_, c) => row.reduce((q, v, m) => q + v * inv[m][c], 0)));
  return full.map((row, a) => Array.from(row, (v, b) => (v / (scale[a] * scale[b])) * (n / (n - 1))));
}

/**
 * @param {Float64Array} y
 * @param {Float64Array[]} predictors  columns without intercept
 * @param {'logit'|'probit'|'poisson'|'negbin'} familyName
 * @param {{ alpha?: number, robust?: boolean }} [options]  alpha: NB dispersion; robust: sandwich (Huber–White) covariance
 * @returns null when the weighted design matrix is singular
 */
export function fitGlm(y, predictors, familyName, { alpha = 0, robust = false } = {}) {
  const n = y.length;
  const family = familyOf(familyName, alpha);
  const { Z, scale } = scaleColumns(withIntercept(predictors));
  const k = Z.length;
  const coef = new Float64Array(k);
  const eta = new Float64Array(n), mu = new Float64Array(n);
  const ybar = y.reduce((a, b) => a + b, 0) / n;
  if (familyName === 'poisson' || familyName === 'negbin') coef[0] = Math.log(Math.max(ybar, 1e-6));

  const refresh = () => {
    let logLik = 0;
    for (let i = 0; i < n; i++) {
      let e = 0;
      for (let j = 0; j < k; j++) e += Z[j][i] * coef[j];
      eta[i] = e;
      mu[i] = family.mu(e);
      logLik += family.logLik(y[i], mu[i]);
    }
    return logLik;
  };
  const weights = () => Float64Array.from(mu, (m, i) => { const d = family.dmu(eta[i], m); return Math.max((d * d) / family.variance(m), 1e-10); });

  let logLik = refresh();
  let converged = false;
  let inv = null;
  for (let iter = 0; iter < MAX_ITERATIONS && !converged; iter++) {
    const w = weights();
    inv = invertSPD(gram(Z, w));
    if (!inv) return null;
    const score = Z.map((col) => { let q = 0; for (let i = 0; i < n; i++) q += col[i] * w[i] * (y[i] - mu[i]) / family.dmu(eta[i], mu[i]); return q; });
    const step = inv.map((row) => row.reduce((q, v, c) => q + v * score[c], 0));

    const previous = coef.slice();       // step halving keeps the likelihood from decreasing
    let factor = 1, next = logLik;
    for (let h = 0; h < 14; h++) {
      for (let j = 0; j < k; j++) coef[j] = previous[j] + factor * step[j];
      next = refresh();
      if (Number.isFinite(next) && next >= logLik - 1e-10) break;
      factor /= 2;
    }
    converged = Math.max(...step.map(Math.abs)) * factor < 1e-8 || Math.abs(next - logLik) < 1e-10;
    logLik = next;
  }
  inv = invertSPD(gram(Z, weights())) || inv;

  const beta = Array.from(coef, (v, j) => v / scale[j]);
  const cov = robust ? sandwichCovariance(Z, inv, scale, y, mu, eta, family) : inv.map((row, a) => Array.from(row, (v, b) => v / (scale[a] * scale[b])));
  const se = beta.map((_, j) => Math.sqrt(Math.max(cov[j][j], 0)));

  // intercept-only model for the likelihood-ratio test
  const nullMu = familyName === 'logit' || familyName === 'probit' ? Math.min(Math.max(ybar, 1e-9), 1 - 1e-9) : Math.max(ybar, 1e-9);
  let nullLogLik = 0;
  for (let i = 0; i < n; i++) nullLogLik += family.logLik(y[i], nullMu);

  let pearson = 0, meanDerivative = 0;
  for (let i = 0; i < n; i++) {
    pearson += (y[i] - mu[i]) ** 2 / family.variance(mu[i]);
    meanDerivative += family.dmu(eta[i], mu[i]);
  }
  const separated = (familyName === 'logit' || familyName === 'probit')
    && (Math.max(...Array.from(coef, Math.abs)) > 1e3 || mu.some((m) => m < 1e-7 || m > 1 - 1e-7));

  return {
    beta, se, cov, mu, logLik, nullLogLik, converged, n, k, separated,
    dispersion: pearson / (n - k),      // Pearson χ² / df; about 1 for a well-specified Poisson model
    meanDerivative: meanDerivative / n, // average dμ/dη, used for average marginal effects
  };
}

/** Negative binomial: pick α by golden-section search on the profile log-likelihood. */
export function fitNegBin(y, predictors, { robust = false } = {}) {
  const objective = (logAlpha) => fitGlm(y, predictors, 'negbin', { alpha: Math.exp(logAlpha) })?.logLik ?? -Infinity;
  const phi = (Math.sqrt(5) - 1) / 2;
  let lo = -7, hi = 3;
  let c = hi - phi * (hi - lo), d = lo + phi * (hi - lo);
  let fc = objective(c), fd = objective(d);
  for (let i = 0; i < 28; i++) {
    if (fc > fd) { hi = d; d = c; fd = fc; c = hi - phi * (hi - lo); fc = objective(c); }
    else { lo = c; c = d; fc = fd; d = lo + phi * (hi - lo); fd = objective(d); }
  }
  const alpha = Math.exp((lo + hi) / 2);
  const fit = fitGlm(y, predictors, 'negbin', { alpha, robust });
  return fit && { ...fit, alpha, atBoundary: alpha < 2e-3 };
}
