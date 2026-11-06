/** Instrumental-variables regression (two-stage least squares). */
import { t } from '../i18n/index.js';
import { mean } from './descriptive.js';
import { chiP } from './distributions.js';
import { gram, invertSPD, scaleColumns, withIntercept } from './linalg.js';
import { fitOls, robustCovariance } from './ols.js';

/**
 * @param {Float64Array} y
 * @param {Float64Array[]} exogenous    included exogenous regressors
 * @param {Float64Array[]} endogenous   regressors suspected to be endogenous
 * @param {Float64Array[]} instruments  excluded instruments (need at least as many as endogenous regressors)
 */
export function fitTwoStageLeastSquares(y, exogenous, endogenous, instruments, robust = false) {
  const n = y.length;
  const allInstruments = [...exogenous, ...instruments];

  // first stage: each endogenous regressor on exogenous + instruments
  const firstStageF = [];
  const fittedEndogenous = [];
  for (const x of endogenous) {
    const full = fitOls(x, allInstruments);
    if (!full) return { error: t('err.firstStageSingular') };
    const restricted = exogenous.length ? fitOls(x, exogenous) : { r2: 0 };
    const q = instruments.length;
    firstStageF.push(((full.r2 - restricted.r2) / q) / ((1 - full.r2) / full.df));
    fittedEndogenous.push(full.fitted);
  }

  // second stage: replace endogenous regressors by their fitted values
  const structural = withIntercept([...exogenous, ...endogenous]);
  const { Z, scale } = scaleColumns(withIntercept([...exogenous, ...fittedEndogenous]));
  const k = Z.length;
  const inv = invertSPD(gram(Z));
  if (!inv) return { error: t('err.secondStageSingular') };
  const zty = Z.map((col) => { let q = 0; for (let i = 0; i < n; i++) q += col[i] * y[i]; return q; });
  const beta = inv.map((row) => row.reduce((q, v, c) => q + v * zty[c], 0)).map((v, j) => v / scale[j]);

  // residuals use the actual (not fitted) endogenous regressors
  const resid = new Float64Array(n);
  let sse = 0, sst = 0;
  const yMean = mean(y);
  for (let i = 0; i < n; i++) {
    let f = 0;
    for (let j = 0; j < k; j++) f += structural[j][i] * beta[j];
    resid[i] = y[i] - f;
    sse += resid[i] ** 2;
    sst += (y[i] - yMean) ** 2;
  }
  const df = n - k;
  const cov = robust
    ? robustCovariance(Z, inv, resid, scale, n, df)
    : inv.map((row, a) => Array.from(row, (v, b) => ((sse / df) * v) / (scale[a] * scale[b])));
  const se = beta.map((_, j) => Math.sqrt(Math.max(cov[j][j], 0)));

  // Sargan over-identification test (only when there are more instruments than endogenous regressors)
  let sargan = null;
  if (instruments.length > endogenous.length) {
    const aux = fitOls(resid, allInstruments);
    if (aux) {
      const statistic = n * aux.r2, dfJ = instruments.length - endogenous.length;
      sargan = { statistic, df: dfJ, p: chiP(statistic, dfJ) };
    }
  }
  return {
    beta, se, cov, resid, fitted: Float64Array.from(y, (v, i) => v - resid[i]), actual: y, n, k, df, sargan,
    firstStageF: Math.min(...firstStageF), r2: 1 - sse / sst, rmse: Math.sqrt(sse / df),
  };
}
