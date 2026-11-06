/** Lasso and ridge regression with 5-fold cross-validated penalty. No standard errors are produced. */
import { mean, sd } from './descriptive.js';
import { invertSPD } from './linalg.js';

const FOLDS = 5;
const PATH_LENGTH = 50;

const softThreshold = (z, gamma) => Math.sign(z) * Math.max(Math.abs(z) - gamma, 0);

/** Coordinate descent for (1/2n)‖y − Xb‖² + λ‖b‖₁ on standardized data. */
function lassoCoefficients(X, y, lambda, start) {
  const p = X.length, n = y.length;
  const b = Float64Array.from(start);
  const residual = Float64Array.from(y, (v, i) => { let f = v; for (let j = 0; j < p; j++) f -= X[j][i] * b[j]; return f; });
  for (let sweep = 0; sweep < 500; sweep++) {
    let largest = 0;
    for (let j = 0; j < p; j++) {
      let rho = 0;
      for (let i = 0; i < n; i++) rho += X[j][i] * (residual[i] + X[j][i] * b[j]);
      const updated = softThreshold(rho / n, lambda);      // columns have unit variance
      const delta = updated - b[j];
      if (delta !== 0) for (let i = 0; i < n; i++) residual[i] -= X[j][i] * delta;
      b[j] = updated;
      largest = Math.max(largest, Math.abs(delta));
    }
    if (largest < 1e-7) break;
  }
  return b;
}

/** Closed-form ridge solution on standardized data. */
function ridgeCoefficients(X, y, lambda) {
  const p = X.length, n = y.length;
  const A = Array.from({ length: p }, (_, a) => Float64Array.from({ length: p }, (_, b) => {
    let q = 0;
    for (let i = 0; i < n; i++) q += X[a][i] * X[b][i];
    return q / n + (a === b ? lambda : 0);
  }));
  const inv = invertSPD(A);
  if (!inv) return null;
  const xty = X.map((col) => col.reduce((q, v, i) => q + (v * y[i]) / n, 0));
  return Float64Array.from(inv.map((row) => row.reduce((q, v, c) => q + v * xty[c], 0)));
}

function standardize(columns) {
  const means = columns.map(mean), sds = columns.map(sd);
  return { Z: columns.map((c, j) => c.map((v) => (v - means[j]) / sds[j])), means, sds };
}

/**
 * @param {'lasso'|'ridge'} kind
 * @returns coefficients in original units, chosen penalty and cross-validated error
 */
export function fitPenalized(y, predictors, kind) {
  const n = y.length, p = predictors.length;
  const { Z, means, sds } = standardize(predictors);
  const yMean = mean(y);
  const yc = y.map((v) => v - yMean);

  const solve = (X, target, lambda, warm) => (kind === 'lasso' ? lassoCoefficients(X, target, lambda, warm) : ridgeCoefficients(X, target, lambda));
  const maxLambda = kind === 'lasso'
    ? Math.max(...Z.map((col) => Math.abs(col.reduce((q, v, i) => q + v * yc[i], 0)) / n))
    : 10;
  const lambdas = Array.from({ length: PATH_LENGTH }, (_, i) => maxLambda * 10 ** (-3 * (i / (PATH_LENGTH - 1))));

  // cross-validation error for each penalty
  const errors = new Array(PATH_LENGTH).fill(0);
  for (let fold = 0; fold < FOLDS; fold++) {
    const train = [], test = [];
    for (let i = 0; i < n; i++) (i % FOLDS === fold ? test : train).push(i);
    const Xtrain = Z.map((c) => Float64Array.from(train, (i) => c[i]));
    const ytrain = Float64Array.from(train, (i) => yc[i]);
    let warm = new Float64Array(p);
    lambdas.forEach((lambda, l) => {
      const b = solve(Xtrain, ytrain, lambda, warm);
      if (!b) { errors[l] = Infinity; return; }
      warm = b;
      for (const i of test) {
        let f = 0;
        for (let j = 0; j < p; j++) f += Z[j][i] * b[j];
        errors[l] += (yc[i] - f) ** 2 / n;
      }
    });
  }
  const best = errors.indexOf(Math.min(...errors));
  const lambda = lambdas[best];
  const b = solve(Z, yc, lambda, new Float64Array(p));
  if (!b) return null;

  const beta = Array.from(b, (v, j) => v / sds[j]);
  const intercept = yMean - beta.reduce((q, v, j) => q + v * means[j], 0);
  let sse = 0, sst = 0;
  const fitted = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let f = 0;
    for (let j = 0; j < p; j++) f += Z[j][i] * b[j];
    fitted[i] = f + yMean;
    sse += (y[i] - fitted[i]) ** 2;
    sst += (y[i] - yMean) ** 2;
  }
  return {
    intercept, beta, sdX: sds, lambda, cvMse: errors[best], r2: 1 - sse / sst, n, k: p + 1,
    selected: beta.filter((v) => Math.abs(v) > 1e-10).length, fitted, resid: y.map((v, i) => v - fitted[i]), actual: y,
  };
}
