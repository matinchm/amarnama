/**
 * Models for categorical outcomes, fitted by Newton–Raphson maximum likelihood:
 *   fitOrderedLogit — ordered categories (e.g. a 1–5 satisfaction score)
 *   fitMultinomial  — unordered categories with more than two levels
 */
import { gram, invertSPD, scaleColumns, withIntercept } from './linalg.js';

// ---------- optimizer ----------

/** Gradient and Hessian by central finite differences. */
function numericDerivatives(f) {
  return (x) => {
    const p = x.length;
    const h = Float64Array.from(x, (v) => 1e-4 * (1 + Math.abs(v)));
    const g = new Float64Array(p);
    const H = Array.from({ length: p }, () => new Float64Array(p));
    const f0 = f(x);
    const shifted = (i, di, j = -1, dj = 0) => {
      const y = x.slice();
      y[i] += di;
      if (j >= 0) y[j] += dj;
      return f(y);
    };
    for (let i = 0; i < p; i++) {
      const up = shifted(i, h[i]), down = shifted(i, -h[i]);
      g[i] = (up - down) / (2 * h[i]);
      H[i][i] = (up - 2 * f0 + down) / (h[i] * h[i]);
      for (let j = i + 1; j < p; j++) {
        const value = (shifted(i, h[i], j, h[j]) - shifted(i, h[i], j, -h[j]) - shifted(i, -h[i], j, h[j]) + shifted(i, -h[i], j, -h[j])) / (4 * h[i] * h[j]);
        H[i][j] = H[j][i] = value;
      }
    }
    return { g, H };
  };
}

/** Maximize f from `start`. Returns the optimum, its value and the covariance matrix (inverse of −Hessian). */
function newtonMaximize(f, start, derivatives = numericDerivatives(f), maxIterations = 80) {
  let x = Float64Array.from(start);
  let value = f(x);
  let converged = false;
  for (let iter = 0; iter < maxIterations && !converged; iter++) {
    const { g, H } = derivatives(x);
    const inv = invertSPD(H.map((row) => Array.from(row, (v) => -v)));
    const direction = inv ? inv.map((row) => row.reduce((q, v, c) => q + v * g[c], 0)) : Array.from(g, (v) => v * 0.01);
    let t = 1, candidate = x, next = value;
    for (let s = 0; s < 30; s++) {
      candidate = x.map((v, i) => v + t * direction[i]);
      next = f(candidate);
      if (Number.isFinite(next) && next > value) break;
      t /= 2;
      next = -Infinity;
    }
    if (!(next > value)) { converged = Math.max(...Array.from(g, Math.abs)) < 1e-4; break; }
    converged = Math.max(...direction.map((d) => Math.abs(t * d))) < 1e-8;
    x = candidate; value = next;
  }
  const { H } = derivatives(x);
  const cov = invertSPD(H.map((row) => Array.from(row, (v) => -v)));
  return { x, value, cov, converged };
}

const logistic = (v) => 1 / (1 + Math.exp(-v));

// ---------- ordered logit ----------

/**
 * @param {Float64Array} y  integer category index 0..J-1
 * @param {Float64Array[]} predictors
 * @param {number} levelCount  J
 */
export function fitOrderedLogit(y, predictors, levelCount) {
  const n = y.length, p = predictors.length, J = levelCount;
  const { Z, scale } = scaleColumns(predictors);
  const counts = new Array(J).fill(0);
  y.forEach((v) => counts[v]++);

  const cutpointsOf = (theta) => {
    const cuts = [theta[p]];
    for (let j = 1; j < J - 1; j++) cuts.push(cuts[j - 1] + Math.exp(theta[p + j]));
    return cuts;
  };
  const probabilities = (theta) => {
    const cuts = cutpointsOf(theta);
    return Array.from({ length: n }, (_, i) => {
      let eta = 0;
      for (let j = 0; j < p; j++) eta += Z[j][i] * theta[j];
      const cumulative = [0, ...cuts.map((c) => logistic(c - eta)), 1];
      return Array.from({ length: J }, (_, j) => Math.max(cumulative[j + 1] - cumulative[j], 1e-12));
    });
  };
  const logLik = (theta) => {            // hot path (called hundreds of times per fit): no per-row allocation
    const cuts = cutpointsOf(theta);
    let total = 0;
    for (let i = 0; i < n; i++) {
      let eta = 0;
      for (let j = 0; j < p; j++) eta += Z[j][i] * theta[j];
      const upper = y[i] === J - 1 ? 1 : logistic(cuts[y[i]] - eta);
      const lower = y[i] === 0 ? 0 : logistic(cuts[y[i] - 1] - eta);
      total += Math.log(Math.max(upper - lower, 1e-12));
    }
    return total;
  };

  // start: zero effects, thresholds at the empirical cumulative logits
  const start = new Float64Array(p + J - 1);
  let cumulative = 0, previousCut = 0;
  for (let j = 0; j < J - 1; j++) {
    cumulative += counts[j] / n;
    const cut = Math.log(Math.min(Math.max(cumulative, 1e-6), 1 - 1e-6) / (1 - Math.min(Math.max(cumulative, 1e-6), 1 - 1e-6)));
    start[p + j] = j === 0 ? cut : Math.log(Math.max(cut - previousCut, 0.05));
    previousCut = cut;
  }
  const fit = newtonMaximize(logLik, start);
  if (!fit.cov) return null;

  const probs = probabilities(fit.x);
  const correct = probs.reduce((q, row, i) => q + (row.indexOf(Math.max(...row)) === y[i] ? 1 : 0), 0);
  const nullLogLik = counts.reduce((q, c) => q + (c ? c * Math.log(c / n) : 0), 0);
  return {
    beta: Array.from({ length: p }, (_, j) => fit.x[j] / scale[j]),
    se: Array.from({ length: p }, (_, j) => Math.sqrt(Math.max(fit.cov[j][j], 0)) / scale[j]),
    cutpoints: cutpointsOf(fit.x), logLik: fit.value, nullLogLik, converged: fit.converged,
    accuracy: correct / n, baseAccuracy: Math.max(...counts) / n, n, k: p + J - 1,
  };
}

// ---------- multinomial logit ----------

/**
 * @param {Float64Array} y  integer class index 0..J-1, class 0 is the base category
 * @returns coefficients per non-base class, in original units: coef[class-1][0] is the intercept
 */
export function fitMultinomial(y, predictors, levelCount) {
  const n = y.length, J = levelCount;
  const { Z, scale } = scaleColumns(withIntercept(predictors));
  const k = Z.length, size = (J - 1) * k;

  const linearPredictors = (theta) => Array.from({ length: n }, (_, i) => {
    const eta = new Float64Array(J);               // eta[0] = 0 for the base class
    for (let j = 1; j < J; j++) {
      let e = 0;
      for (let a = 0; a < k; a++) e += Z[a][i] * theta[(j - 1) * k + a];
      eta[j] = e;
    }
    return eta;
  });
  const softmax = (eta) => {
    const top = Math.max(...eta);
    const exps = eta.map((v) => Math.exp(v - top));
    const total = exps.reduce((a, b) => a + b, 0);
    return exps.map((v) => v / total);
  };
  const logLik = (theta) => {
    let total = 0;
    linearPredictors(theta).forEach((eta, i) => {
      const top = Math.max(...eta);
      total += eta[y[i]] - top - Math.log(eta.reduce((q, v) => q + Math.exp(v - top), 0));
    });
    return total;
  };
  const derivatives = (theta) => {
    const g = new Float64Array(size);
    const H = Array.from({ length: size }, () => new Float64Array(size));
    linearPredictors(theta).forEach((eta, i) => {
      const prob = softmax(eta);
      for (let j = 1; j < J; j++) {
        const residual = (y[i] === j ? 1 : 0) - prob[j];
        for (let a = 0; a < k; a++) {
          g[(j - 1) * k + a] += Z[a][i] * residual;
          for (let l = 1; l < J; l++) {
            const w = prob[j] * ((j === l ? 1 : 0) - prob[l]);
            for (let b = 0; b < k; b++) H[(j - 1) * k + a][(l - 1) * k + b] -= Z[a][i] * Z[b][i] * w;
          }
        }
      }
    });
    return { g, H };
  };

  const fit = newtonMaximize(logLik, new Float64Array(size), derivatives, 60);
  if (!fit.cov) return null;

  const counts = new Array(J).fill(0);
  y.forEach((v) => counts[v]++);
  const predicted = linearPredictors(fit.x).map((eta) => eta.indexOf(Math.max(...eta)));
  const correct = predicted.reduce((q, c, i) => q + (c === y[i] ? 1 : 0), 0);
  const coef = [], se = [];
  for (let j = 1; j < J; j++) {
    coef.push(Array.from({ length: k }, (_, a) => fit.x[(j - 1) * k + a] / scale[a]));
    se.push(Array.from({ length: k }, (_, a) => Math.sqrt(Math.max(fit.cov[(j - 1) * k + a][(j - 1) * k + a], 0)) / scale[a]));
  }
  return {
    coef, se, logLik: fit.value, nullLogLik: counts.reduce((q, c) => q + (c ? c * Math.log(c / n) : 0), 0),
    converged: fit.converged, accuracy: correct / n, baseAccuracy: Math.max(...counts) / n, n, k, parameters: size,
  };
}
