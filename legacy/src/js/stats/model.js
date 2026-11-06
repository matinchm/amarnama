/**
 * Regression entry point: `fitModel(spec)` prepares the data, runs the chosen method and returns
 * one result shape for the UI:
 *   { method, family, y, n, k, rows, fit, warnings, dropped, totalRows, ratioLabel?, seType, cluster?,
 *     jointTests?, checks?, ...plot data }
 * Each row is { name, meta, group, b, se, stat, p, lo, hi, sb, slo, shi, ratio?, effect? }.
 * `fit` always carries `aic`/`bic` when a likelihood is available.
 */
import { isUsable } from '../data/columns.js';
import { t } from '../i18n/index.js';
import { sd } from './descriptive.js';
import { chiP, fP } from './distributions.js';
import { buildPredictors, buildTerms, completeRows, encodeGroups, groupKeys, takeRows } from './design.js';
import { fitGlm, fitNegBin } from './glm.js';
import { fitMultinomial, fitOrderedLogit } from './discrete.js';
import { fitTwoStageLeastSquares } from './iv.js';
import { findDependentColumns, invertSPD } from './linalg.js';
import { CLUSTER_METHODS, METHODS, ROBUST_METHODS, defaultMethod, isCountLike } from './methods.js';
import { breuschPagan, fitOls } from './ols.js';
import { fitFixedEffects } from './panel.js';
import { fitPenalized } from './penalized.js';
import { fitQuantile } from './quantile.js';
import { rowBuilder } from './results.js';
import { auc, rocCurve } from './roc.js';

const MIN_ROWS_PER_PREDICTOR = 10;
const VIF_LIMIT = 10;
const MIN_CLUSTERS = 30;          // cluster-robust inference is unreliable with fewer clusters
const singular = () => ({ error: t('err.singular') });

// ---------- diagnostics ----------

/** Variance inflation factors from the inverse correlation matrix of the predictors. */
function varianceInflation(columns) {
  if (columns.length < 2) return columns.map(() => 1);
  const n = columns[0].length;
  const means = columns.map((c) => c.reduce((a, b) => a + b, 0) / n);
  const sds = columns.map((c) => sd(c));
  const R = columns.map((a, i) => Float64Array.from(columns, (b, j) => {
    let q = 0;
    for (let r = 0; r < n; r++) q += (a[r] - means[i]) * (b[r] - means[j]);
    return q / ((n - 1) * sds[i] * sds[j]);
  }));
  const inv = invertSPD(R);
  return inv ? inv.map((row, i) => row[i]) : columns.map(() => Infinity);
}

/** Add VIF to predictor rows and warn about multicollinearity. */
function attachVif(rows, X, warnings) {
  const vif = varianceInflation(X);
  rows.filter((r) => r.meta).forEach((r, i) => { r.vif = vif[i]; });
  if (vif.some((v) => v > VIF_LIMIT)) warnings.push(t('warn.vif'));
}

/** Akaike and Bayesian information criteria; `parameters` counts estimated coefficients (Stata convention). */
const infoCriteria = (logLik, parameters, n) => ({ logLik, aic: -2 * logLik + 2 * parameters, bic: -2 * logLik + parameters * Math.log(n) });

const likelihoodRatio = (logLik, nullLogLik, df, parameters, n) => {
  const lr = 2 * (logLik - nullLogLik);
  return { lr, df1: df, pLR: chiP(lr, df), pseudo: 1 - logLik / nullLogLik, ...infoCriteria(logLik, parameters, n) };
};

/**
 * Joint Wald test that all dummies of a categorical variable are zero (e.g. "does city matter at all?").
 * @param offset  index of the first predictor in `beta` (1 when an intercept comes first)
 * @param df      residual df for an F test; null → χ² test
 */
function jointTests(predictors, beta, cov, offset, df) {
  const bySource = new Map();
  predictors.forEach((p, j) => {
    if (p.meta.kind !== 'dummy' || p.meta.source.type !== 'categorical') return;
    if (!bySource.has(p.meta.source)) bySource.set(p.meta.source, []);
    bySource.get(p.meta.source).push(j + offset);
  });
  const tests = [];
  for (const [source, idx] of bySource) {
    if (idx.length < 2) continue;
    const inv = invertSPD(idx.map((a) => idx.map((b) => cov[a][b])));
    if (!inv) continue;
    const b = idx.map((i) => beta[i]);
    const wald = b.reduce((q, bi, a) => q + bi * inv[a].reduce((r, v, c) => r + v * b[c], 0), 0);
    const q = idx.length;
    tests.push(df ? { name: source.name, q, test: 'F', stat: wald / q, p: fP(wald / q, q, df) } : { name: source.name, q, test: 'χ²', stat: wald, p: chiP(wald, q) });
  }
  return tests;
}

/** How standard errors were computed, for footnotes and exports. */
function seTypeOf(c, method) {
  if (method === 'fe') return 'cluster';
  if (method === 'quantile') return 'bootstrap';
  if (METHODS[method].family === 'penalized') return 'none';
  if (c.clusters && CLUSTER_METHODS.has(method)) return 'cluster';
  return c.spec.robust && ROBUST_METHODS.has(method) ? 'robust' : 'classic';
}

// ---------- methods (each receives the prepared context `c`) ----------

/** Classic OLS assumption checks, each with a pass/warn status for the report. */
function olsChecks({ n, k, rows, bp, resid, rmse }) {
  const checks = [];
  const perVariable = n / (k - 1);
  checks.push({ id: 'size', status: perVariable >= MIN_ROWS_PER_PREDICTOR ? 'pass' : 'warn', value: perVariable });
  const maxVif = Math.max(...rows.filter((r) => r.meta).map((r) => r.vif ?? 1));
  checks.push({ id: 'vif', status: maxVif <= VIF_LIMIT ? 'pass' : 'warn', value: maxVif });
  if (bp) checks.push({ id: 'hetero', status: bp.p >= 0.05 ? 'pass' : 'warn', value: bp.p });
  // Jarque–Bera normality test on the residuals
  const mean = resid.reduce((a, b) => a + b, 0) / n;
  let m2 = 0, m3 = 0, m4 = 0;
  for (const e of resid) { const d = e - mean; m2 += d * d; m3 += d ** 3; m4 += d ** 4; }
  m2 /= n; m3 /= n; m4 /= n;
  const jb = (n / 6) * ((m3 / m2 ** 1.5) ** 2 + ((m4 / (m2 * m2)) - 3) ** 2 / 4);
  checks.push({ id: 'normality', status: chiP(jb, 2) >= 0.05 ? 'pass' : 'warn', value: chiP(jb, 2) });
  const outliers = resid.filter((e) => Math.abs(e / rmse) > 3).length;
  checks.push({ id: 'outliers', status: outliers === 0 ? 'pass' : 'warn', value: outliers });
  return checks;
}

function runOls(c) {
  const lpm = c.outcome.type === 'binary';                 // linear probability model: always heteroskedastic
  if (lpm) { c.spec.robust = true; c.warnings.push(t('warn.lpm')); }
  const fit = fitOls(c.yv, c.X, { robust: c.spec.robust, clusters: c.clusters });
  if (!fit) return singular();
  const inferenceDf = c.clusters ? c.clusters.count - 1 : fit.df;   // Stata uses G−1 with clustered errors
  const row = rowBuilder(inferenceDf);
  const sdY = sd(c.yv);
  const rows = [row({ name: t('coef.constant'), b: fit.beta[0], se: fit.se[0] }),
    ...c.predictors.map((p, j) => row({ name: p.name, meta: p.meta, b: fit.beta[j + 1], se: fit.se[j + 1], sdX: sd(c.X[j]), sdY }))];
  attachVif(rows, c.X, c.warnings);

  const df1 = fit.k - 1;
  const F = (fit.sst - fit.sse) / df1 / (fit.sse / fit.df);
  const bpRaw = breuschPagan(fit.resid, c.X);
  const bp = bpRaw && { ...bpRaw, p: chiP(bpRaw.lm, bpRaw.df) };
  if (bp && bp.p < 0.05 && !c.spec.robust && !c.clusters) c.warnings.push(t('warn.heteroskedasticity'));
  return {
    rows, actual: c.yv, fitted: fit.fitted, resid: fit.resid, robust: c.spec.robust, lpm,
    jointTests: jointTests(c.predictors, fit.beta, fit.cov, 1, inferenceDf),
    checks: olsChecks({ n: c.n, k: fit.k, rows, bp, resid: fit.resid, rmse: Math.sqrt(fit.sigma2) }),
    fit: { r2: fit.r2, adj: 1 - ((1 - fit.r2) * (c.n - 1)) / fit.df, F, pF: fP(F, df1, fit.df), df1, df2: fit.df, rmse: Math.sqrt(fit.sigma2), bp, ...infoCriteria(fit.logLik, fit.k, c.n) },
  };
}

function runQuantile(c) {
  const tau = c.spec.tau ?? 0.5;
  const fit = fitQuantile(c.yv, c.X, tau);
  if (!fit) return singular();
  const row = rowBuilder(null);
  const sdY = sd(c.yv);
  const rows = [row({ name: t('coef.constant'), b: fit.beta[0], se: fit.se[0] }),
    ...c.predictors.map((p, j) => row({ name: p.name, meta: p.meta, b: fit.beta[j + 1], se: fit.se[j + 1], sdX: sd(c.X[j]), sdY }))];
  c.warnings.push(t('warn.quantileBootstrap', { runs: fit.bootstrapRuns }));
  return { rows, fit: { tau, pseudo: fit.pseudoR2 } };
}

function runFixedEffects(c) {
  const fit = fitFixedEffects(c.yv, c.X, c.entityKeys);
  if (fit.error) return fit;
  const kept = fit.keptIndexes.map((j) => c.predictors[j]);
  fit.droppedIndexes.forEach((j) => c.dropped.push(c.predictors[j].name));
  if (fit.droppedIndexes.length) c.warnings.push(t('warn.feDropped', { names: fit.droppedIndexes.map((j) => c.predictors[j].name).join(', ') }));
  const row = rowBuilder(fit.df);
  const sdY = sd(c.yv);
  const rows = kept.map((p, j) => row({ name: p.name, meta: p.meta, b: fit.beta[j], se: fit.se[j], sdX: sd(c.X[fit.keptIndexes[j]]), sdY }));
  c.warnings.push(t('warn.feCluster'));
  if (fit.groups < MIN_CLUSTERS) c.warnings.push(t('warn.fewClusters', { count: fit.groups }));
  return { rows, k: fit.k, actual: fit.actual, fitted: fit.fitted, resid: fit.resid, fit: { r2: fit.r2Within, groups: fit.groups, rmse: fit.rmse } };
}

function runIv(c) {
  const endogenous = c.predictors.filter((p) => c.spec.endogenous.has(p.meta.source.name));
  const exogenous = c.predictors.filter((p) => !c.spec.endogenous.has(p.meta.source.name));
  if (!endogenous.length) return { error: t('err.needEndogenous') };
  if (c.instrumentValues.length < endogenous.length) return { error: t('err.fewInstruments') };

  const fit = fitTwoStageLeastSquares(c.yv, exogenous.map((p) => p.values), endogenous.map((p) => p.values), c.instrumentValues, c.spec.robust);
  if (fit.error) return fit;
  const ordered = [...exogenous, ...endogenous];
  const row = rowBuilder(fit.df);
  const sdY = sd(c.yv);
  const rows = [row({ name: t('coef.constant'), b: fit.beta[0], se: fit.se[0] }),
    ...ordered.map((p, j) => row({ name: p.name, meta: p.meta, b: fit.beta[j + 1], se: fit.se[j + 1], sdX: sd(p.values), sdY }))];
  if (fit.firstStageF < VIF_LIMIT) c.warnings.push(t('warn.ivWeak', { f: fit.firstStageF.toFixed(1) }));
  if (fit.sargan && fit.sargan.p < 0.05) c.warnings.push(t('warn.ivSargan'));
  c.warnings.push(t('warn.ivEndogenous', { names: endogenous.map((p) => p.name).join(', ') }));
  return { rows, k: fit.k, actual: fit.actual, fitted: fit.fitted, resid: fit.resid, robust: c.spec.robust, fit: { r2: fit.r2, rmse: fit.rmse, firstStageF: fit.firstStageF, sargan: fit.sargan } };
}

function runPenalized(c, kind) {
  const fit = fitPenalized(c.yv, c.X, kind);
  if (!fit) return singular();
  const sdY = sd(c.yv);
  const blank = { se: NaN, stat: NaN, p: NaN, lo: NaN, hi: NaN };
  const rows = [{ name: t('coef.constant'), meta: null, group: null, b: fit.intercept, ...blank },
    ...c.predictors.map((p, j) => {
      const sb = (fit.beta[j] * fit.sdX[j]) / sdY;
      return { name: p.name, meta: p.meta, group: null, b: fit.beta[j], ...blank, sb, slo: sb, shi: sb, selected: Math.abs(fit.beta[j]) > 1e-10 };
    })];
  c.warnings.push(t('warn.penalized'));
  return { rows, actual: c.yv, fitted: fit.fitted, resid: fit.resid, fit: { lambda: fit.lambda, cvMse: fit.cvMse, r2: fit.r2, selected: fit.selected, total: c.predictors.length } };
}

/** Logit / probit / Poisson / negative binomial share one report shape. */
function runGlm(c, familyName) {
  const isBinary = familyName === 'logit' || familyName === 'probit';
  const robust = Boolean(c.spec.robust);
  const fit = familyName === 'negbin' ? fitNegBin(c.yv, c.X, { robust }) : fitGlm(c.yv, c.X, familyName, { robust });
  if (!fit) return singular();
  const events = isBinary ? c.yv.reduce((a, b) => a + b, 0) : 0;
  if (isBinary && (events < 5 || c.n - events < 5)) return { error: t('err.rareOutcome') };
  if (fit.separated) c.warnings.push(t('warn.separation'));
  if (!fit.converged) c.warnings.push(t('warn.noConverge'));
  if (isBinary) {
    const perVariable = MIN_ROWS_PER_PREDICTOR * (fit.k - 1);
    if (events < perVariable || c.n - events < perVariable) c.warnings.push(t('warn.fewEvents'));
  }
  if (familyName === 'poisson' && fit.dispersion > 1.5) c.warnings.push(t('warn.overdispersion', { ratio: fit.dispersion.toFixed(2) }));
  if (familyName === 'negbin' && fit.atBoundary) c.warnings.push(t('warn.alphaZero'));

  const row = rowBuilder(null);
  const rows = [row({ name: t('coef.constant'), b: fit.beta[0], se: fit.se[0] }),
    ...c.predictors.map((p, j) => row({ name: p.name, meta: p.meta, b: fit.beta[j + 1], se: fit.se[j + 1], sdX: sd(c.X[j]) }))];
  rows.filter((r) => r.meta).forEach((r) => {
    if (familyName !== 'probit') { r.ratio = Math.exp(r.b); r.ratioLo = Math.exp(r.lo); r.ratioHi = Math.exp(r.hi); }
    if (isBinary) r.effect = r.b * fit.meanDerivative;       // average marginal effect on the probability
  });
  attachVif(rows, c.X, c.warnings);

  const parameters = fit.k + (familyName === 'negbin' ? 1 : 0);
  const result = {
    rows, robust, ratioLabel: familyName === 'logit' ? 'OR' : isBinary ? null : 'IRR', actual: c.yv, fitted: fit.mu,
    jointTests: jointTests(c.predictors, fit.beta, fit.cov, 1, null),
    fit: likelihoodRatio(fit.logLik, fit.nullLogLik, fit.k - 1, parameters, c.n),
  };
  if (isBinary) {
    const correct = fit.mu.reduce((q, p, i) => q + ((p >= 0.5 ? 1 : 0) === c.yv[i] ? 1 : 0), 0);
    Object.assign(result.fit, { acc: correct / c.n, base: Math.max(events, c.n - events) / c.n, auc: auc(c.yv, fit.mu), events, nonEvents: c.n - events });
    result.roc = rocCurve(c.yv, fit.mu);
  } else {
    result.fit.dispersion = fit.dispersion;
    if (familyName === 'negbin') result.fit.alpha = fit.alpha;
  }
  return result;
}

function runOrdered(c) {
  const levelCount = c.outcome.levels.length;
  const fit = fitOrderedLogit(c.yv, c.X, levelCount);
  if (!fit) return singular();
  if (!fit.converged) c.warnings.push(t('warn.noConverge'));
  c.warnings.push(t('warn.proportionalOdds'));
  const row = rowBuilder(null);
  const rows = c.predictors.map((p, j) => {
    const r = row({ name: p.name, meta: p.meta, b: fit.beta[j], se: fit.se[j], sdX: sd(c.X[j]) });
    r.ratio = Math.exp(r.b); r.ratioLo = Math.exp(r.lo); r.ratioHi = Math.exp(r.hi);
    return r;
  });
  attachVif(rows, c.X, c.warnings);
  return {
    rows, k: c.predictors.length, ratioLabel: 'OR', cutpoints: fit.cutpoints, levels: c.outcome.levels,
    fit: { ...likelihoodRatio(fit.logLik, fit.nullLogLik, c.predictors.length, fit.k, c.n), acc: fit.accuracy, base: fit.baseAccuracy },
  };
}

function runMultinomial(c) {
  const levels = c.outcome.levels;
  const fit = fitMultinomial(c.yv, c.X, levels.length);
  if (!fit) return singular();
  if (!fit.converged) c.warnings.push(t('warn.noConverge'));
  const row = rowBuilder(null);
  const rows = [];
  for (let j = 1; j < levels.length; j++) {
    rows.push(row({ name: t('coef.constant'), group: levels[j], b: fit.coef[j - 1][0], se: fit.se[j - 1][0] }));
    c.predictors.forEach((p, a) => {
      const r = row({ name: p.name, meta: p.meta, group: levels[j], b: fit.coef[j - 1][a + 1], se: fit.se[j - 1][a + 1], sdX: sd(c.X[a]) });
      r.ratio = Math.exp(r.b); r.ratioLo = Math.exp(r.lo); r.ratioHi = Math.exp(r.hi);
      rows.push(r);
    });
  }
  return {
    rows, k: fit.parameters, ratioLabel: 'RRR', levels, reference: levels[0],
    fit: { ...likelihoodRatio(fit.logLik, fit.nullLogLik, fit.parameters - (levels.length - 1), fit.parameters, c.n), acc: fit.accuracy, base: fit.baseAccuracy },
  };
}

const RUNNERS = {
  ols: runOls, quantile: runQuantile, fe: runFixedEffects, iv: runIv,
  lasso: (c) => runPenalized(c, 'lasso'), ridge: (c) => runPenalized(c, 'ridge'),
  logit: (c) => runGlm(c, 'logit'), probit: (c) => runGlm(c, 'probit'),
  poisson: (c) => runGlm(c, 'poisson'), negbin: (c) => runGlm(c, 'negbin'),
  ologit: runOrdered, mlogit: runMultinomial,
};

// ---------- data preparation ----------

/** Outcome as numbers: category index for ordinal/multinomial models, the raw numbers otherwise. */
function outcomeValues(outcome, method) {
  if (method === 'ologit' || method === 'mlogit') {
    return Float64Array.from(outcome.cat, (c) => (c == null ? NaN : outcome.levels.indexOf(c)));
  }
  return outcome.num;
}

function validate(spec, method) {
  const { y: outcome } = spec;
  if (!isUsable(outcome)) return t('err.notUsable');
  if (!METHODS[method]?.applies(outcome)) return t('err.methodMismatch');
  if (method === 'fe' && !spec.entity) return t('err.needEntity');
  if (method === 'iv' && !(spec.instruments?.length)) return t('err.needInstruments');
  return null;
}

/**
 * Fit a regression.
 * @param {{ y, xs: object[], method?: string, log?: boolean, robust?: boolean, tau?: number,
 *           entity?: object, cluster?: object, endogenous?: Set<string>, instruments?: object[],
 *           squares?: object[], interaction?: object[]|null }} spec
 * @returns a result object, or `{ error }` with a user-facing message
 */
export function fitModel(spec) {
  const outcome = spec.y;
  const method = spec.method && METHODS[spec.method]?.applies(outcome) ? spec.method : defaultMethod(outcome);
  const invalid = validate({ ...spec, y: outcome }, method);
  if (invalid) return { error: invalid };

  const instrumentPredictors = method === 'iv' ? buildPredictors(spec.instruments, outcome) : [];
  const xs = method === 'iv' ? spec.xs.filter((c) => !spec.instruments.includes(c)) : spec.xs;
  let predictors = [...buildPredictors(xs, outcome), ...buildTerms({ squares: spec.squares ?? [], interaction: spec.interaction ?? null })];
  if (!predictors.length) return { error: t('err.noPredictors') };

  const yAll = outcomeValues(outcome, method);
  // group columns (panel entity, cluster) must be present too
  const groupColumn = method === 'fe' ? spec.entity : CLUSTER_METHODS.has(method) ? spec.cluster ?? null : null;
  const keys = groupColumn ? groupKeys(groupColumn) : null;
  const groupFlag = keys ? Float64Array.from(keys, (k) => (k === null ? NaN : 1)) : null;
  const rows = completeRows([yAll, ...predictors.map((p) => p.values), ...instrumentPredictors.map((p) => p.values), ...(groupFlag ? [groupFlag] : [])]);

  let yv = takeRows(yAll, rows);
  const useLog = Boolean(spec.log) && METHODS[method].family === 'linear' || (spec.log && METHODS[method].family === 'penalized');
  if (useLog) {
    if (yv.some((v) => v <= 0)) return { error: t('err.logPositive') };
    yv = yv.map(Math.log);
  }
  if ((method === 'poisson' || method === 'negbin') && !isCountLike({ ...outcome, num: yv })) return { error: t('err.countOnly') };

  predictors = predictors.map((p) => ({ ...p, values: takeRows(p.values, rows) }));
  const warnings = [], dropped = [];
  if (method !== 'fe') {
    const dependent = new Set(findDependentColumns(predictors.map((p) => p.values)));
    if (dependent.size) {
      predictors.forEach((p, j) => dependent.has(j) && dropped.push(p.name));
      predictors = predictors.filter((_, j) => !dependent.has(j));
      warnings.push(t('warn.collinearDropped', { names: dropped.join(', ') }));
    }
  }
  if (!predictors.length) return { error: t('err.allCollinear') };

  const n = rows.length, k = predictors.length + 1, totalRows = outcome.n;
  if (n < k + 3) return { error: t('err.fewRows', { n, k }) };
  if (n < MIN_ROWS_PER_PREDICTOR * (k - 1) && method !== 'lasso' && method !== 'ridge') warnings.push(t('warn.fewRowsPerVar', { n }));
  if (totalRows > n) warnings.push(t('warn.droppedRows', { count: totalRows - n }));
  if (useLog) warnings.push(t('warn.logY'));

  const context = {
    spec: { ...spec, endogenous: spec.endogenous ?? new Set() }, outcome, predictors, X: predictors.map((p) => p.values),
    yv, n, warnings, dropped,
    instrumentValues: instrumentPredictors.map((p) => takeRows(p.values, rows)),
    entityKeys: method === 'fe' ? rows.map((i) => keys[i]) : null,
    clusters: method !== 'fe' && keys ? encodeGroups(rows.map((i) => keys[i])) : null,
  };
  if (context.clusters) {
    if (context.clusters.count < 2) return { error: t('err.oneCluster') };
    if (context.clusters.count < MIN_CLUSTERS) warnings.push(t('warn.fewClusters', { count: context.clusters.count }));
  }
  const result = RUNNERS[method](context);
  if (result.error) return result;
  return {
    method, family: METHODS[method].family, y: outcome, log: useLog, n, k, totalRows, dropped, warnings, ratioLabel: null,
    seType: seTypeOf(context, method), cluster: groupColumn && method !== 'fe' ? { name: groupColumn.name, count: context.clusters?.count } : null,
    ...result,
  };
}
