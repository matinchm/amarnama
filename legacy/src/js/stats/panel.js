/** Fixed-effects (within) regression for panel data, with standard errors clustered by entity. */
import { t } from '../i18n/index.js';
import { encodeGroups } from './design.js';
import { gram, invertSPD, scaleColumns } from './linalg.js';
import { clusterCovariance } from './ols.js';

/** Subtract each entity's mean. `groups` maps row → entity index. */
function demean(values, groups, groupCount) {
  const sums = new Float64Array(groupCount), counts = new Float64Array(groupCount);
  values.forEach((v, i) => { sums[groups[i]] += v; counts[groups[i]]++; });
  return Float64Array.from(values, (v, i) => v - sums[groups[i]] / counts[groups[i]]);
}

const sumOfSquares = (a) => a.reduce((q, v) => q + v * v, 0);

/**
 * @param {Float64Array} y
 * @param {Float64Array[]} predictors
 * @param {Array} entityKeys  entity identifier for each row
 * @returns { ..., keptIndexes, droppedIndexes } — predictors without within-entity variation are dropped
 */
export function fitFixedEffects(y, predictors, entityKeys) {
  const n = y.length;
  const { groups, count: G } = encodeGroups(entityKeys);

  const yWithin = demean(y, groups, G);
  const withinAll = predictors.map((x) => demean(x, groups, G));
  const keptIndexes = [], droppedIndexes = [];
  withinAll.forEach((x, j) => {
    const total = sumOfSquares(predictors[j]) || 1;
    (sumOfSquares(x) < 1e-10 * total ? droppedIndexes : keptIndexes).push(j);
  });
  const X = keptIndexes.map((j) => withinAll[j]);
  const p = X.length;
  if (!p) return { error: t('err.feConstant'), droppedIndexes };
  if (G < 3) return { error: t('err.feFewGroups') };

  const { Z, scale } = scaleColumns(X);
  const inv = invertSPD(gram(Z));
  if (!inv) return { error: t('err.singular'), droppedIndexes };
  const zty = Z.map((col) => { let q = 0; for (let i = 0; i < n; i++) q += col[i] * yWithin[i]; return q; });
  const scaled = inv.map((row) => row.reduce((q, v, c) => q + v * zty[c], 0));
  const beta = scaled.map((v, j) => v / scale[j]);

  const resid = new Float64Array(n), fitted = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let f = 0;
    for (let j = 0; j < p; j++) f += Z[j][i] * scaled[j];
    fitted[i] = f; resid[i] = yWithin[i] - f;
  }
  const sse = sumOfSquares(resid), sst = sumOfSquares(yWithin);

  // standard errors clustered by entity (CR1)
  const cov = clusterCovariance(Z, inv, resid, scale, groups, G);
  const se = cov.map((row, a) => Math.sqrt(Math.max(row[a], 0)));

  return {
    beta, se, cov, fitted, resid, actual: yWithin, groups: G, n, k: p, droppedIndexes, keptIndexes,
    r2Within: sst > 0 ? 1 - sse / sst : NaN, df: G - 1, rmse: Math.sqrt(sse / Math.max(n - G - p, 1)),
  };
}
