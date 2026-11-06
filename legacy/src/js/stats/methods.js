/** Registry of regression methods: which outcomes each one fits and what the app calls it. */
import { isNumeric } from '../data/columns.js';
import { t } from '../i18n/index.js';

/** Non-negative integer outcome (counts). */
export function isCountLike(col) {
  if (!isNumeric(col)) return false;
  for (let i = 0; i < col.num.length; i++) {
    const v = col.num[i];
    if (Number.isFinite(v) && (v < 0 || !Number.isInteger(v))) return false;
  }
  return true;
}

const numeric = (y) => isNumeric(y);

/**
 * family: how results are reported (linear | binary | count | ordinal | multinomial | penalized)
 * Display names live in the dictionaries as `method.<id>`.
 * applies: whether the method fits a given outcome column
 */
export const METHODS = {
  ols:      { id: 'ols',      family: 'linear',      applies: (y) => isNumeric(y) || y.type === 'binary' },   // binary Y = linear probability model
  quantile: { id: 'quantile', family: 'linear',      applies: numeric },
  fe:       { id: 'fe',       family: 'linear',      applies: numeric },
  iv:       { id: 'iv',       family: 'linear',      applies: numeric },
  lasso:    { id: 'lasso',    family: 'penalized',   applies: numeric },
  ridge:    { id: 'ridge',    family: 'penalized',   applies: numeric },
  poisson:  { id: 'poisson',  family: 'count',       applies: isCountLike },
  negbin:   { id: 'negbin',   family: 'count',       applies: isCountLike },
  logit:    { id: 'logit',    family: 'binary',      applies: (y) => y.type === 'binary' },
  probit:   { id: 'probit',   family: 'binary',      applies: (y) => y.type === 'binary' },
  ologit:   { id: 'ologit',   family: 'ordinal',     applies: (y) => y.type === 'ordinal' },
  mlogit:   { id: 'mlogit',   family: 'multinomial', applies: (y) => y.type === 'categorical' },
};

/** Display name of a method in the current language. */
export const methodLabel = (id) => t(`method.${id}`);

/** Least-squares methods report t statistics; likelihood-based ones report z. */
export const usesTStatistic = (method) => ['ols', 'fe', 'iv'].includes(method);

/** Methods whose standard errors can be made heteroskedasticity-robust (sandwich). */
export const ROBUST_METHODS = new Set(['ols', 'iv', 'logit', 'probit', 'poisson', 'negbin']);

/** Methods that support standard errors clustered by a column. */
export const CLUSTER_METHODS = new Set(['ols']);

/** Methods that support standard errors clustered by a column. */
export const methodsFor = (outcome) => Object.values(METHODS).filter((m) => m.applies(outcome));

/** The method used when the user has not chosen one. */
export function defaultMethod(outcome) {
  if (outcome.type === 'binary') return 'logit';
  if (outcome.type === 'categorical') return 'mlogit';
  if (outcome.type === 'ordinal') return 'ologit';
  return 'ols';
}
