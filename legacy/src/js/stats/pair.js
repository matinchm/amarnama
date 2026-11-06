/**
 * Two-variable analysis. The test is chosen from the variable types:
 *   numeric × numeric         → correlation
 *   categorical × numeric     → Welch t-test (2 groups) or one-way ANOVA (3+ groups)
 *   categorical × categorical → chi-square test of independence
 */
import { isCategorical, isNumeric } from '../data/columns.js';
import { t } from '../i18n/index.js';
import { mean, pearson, ranks, sd, sum } from './descriptive.js';
import { chiP, fP, tCritical, tP } from './distributions.js';

let cache = new WeakMap();   // column → column → result; rebuilt columns invalidate naturally

/** Call when a column is mutated in place (e.g. flipping a binary outcome). */
export function clearPairCache() {
  cache = new WeakMap();
}

/** Spearman rank correlation of a correlation result; computed on demand because ranking is costly. */
export function spearman(result) {
  return pearson(ranks(result.xs), ranks(result.ys)).r;
}

/** Plain-language strength label for |r|, V or η. */
export function strengthWord(v) {
  if (v < 0.1) return t('strength.negligible');
  if (v < 0.3) return t('strength.weak');
  if (v < 0.5) return t('strength.moderate');
  if (v < 0.7) return t('strength.strong');
  return t('strength.veryStrong');
}

const none = (reason) => ({ kind: 'none', reason });

function correlation(a, b) {
  const base = pearson(a.num, b.num);
  if (!(base.n >= 5) || !Number.isFinite(base.r)) return none(t('pair.noCorrData'));
  const xs = [], ys = [];
  for (let i = 0; i < a.n; i++) {
    if (Number.isFinite(a.num[i]) && Number.isFinite(b.num[i])) { xs.push(a.num[i]); ys.push(b.num[i]); }
  }
  return {
    kind: 'corr', a, b, xs, ys, n: base.n, r: base.r, p: base.p, slope: base.slope, intercept: base.intercept,
    strength: Math.abs(base.r),
  };
}

function groupValues(category, numeric) {
  const byLevel = new Map();
  for (let i = 0; i < category.n; i++) {
    const level = category.cat[i], value = numeric.num[i];
    if (level == null || !Number.isFinite(value)) continue;
    if (!byLevel.has(level)) byLevel.set(level, []);
    byLevel.get(level).push(value);
  }
  const order = category.levels.length ? category.levels : [...byLevel.keys()];
  return order
    .filter((level) => (byLevel.get(level)?.length ?? 0) >= 2)
    .map((level) => {
      const values = byLevel.get(level), s = sd(values);
      return { level, n: values.length, mean: mean(values), sd: s, se: s / Math.sqrt(values.length), values };
    });
}

function welchTest(g1, g2) {
  const se = Math.sqrt(g1.sd ** 2 / g1.n + g2.sd ** 2 / g2.n);
  const t = (g1.mean - g2.mean) / se;
  const df = se ** 4 / ((g1.sd ** 2 / g1.n) ** 2 / (g1.n - 1) + (g2.sd ** 2 / g2.n) ** 2 / (g2.n - 1));
  const pooledSd = Math.sqrt(((g1.n - 1) * g1.sd ** 2 + (g2.n - 1) * g2.sd ** 2) / (g1.n + g2.n - 2));
  const diff = g1.mean - g2.mean, margin = tCritical(df) * se;
  return { test: 't', stat: t, df1: df, p: tP(t, df), diff, diffLo: diff - margin, diffHi: diff + margin, d: diff / pooledSd };
}

function groupComparison(a, b) {
  const category = isCategorical(a) ? a : b;
  const numeric = isCategorical(a) ? b : a;
  const groups = groupValues(category, numeric);
  if (groups.length < 2) return none(t('pair.noGroupData'));

  const all = groups.flatMap((g) => g.values);
  const grand = mean(all);
  let between = 0, within = 0;
  for (const g of groups) {
    between += g.n * (g.mean - grand) ** 2;
    for (const v of g.values) within += (v - g.mean) ** 2;
  }
  const eta2 = between + within > 0 ? between / (between + within) : 0;
  const result = { kind: 'group', cat: category, num: numeric, groups, N: all.length, eta2, strength: Math.sqrt(eta2) };

  if (groups.length === 2) return { ...result, ...welchTest(groups[0], groups[1]) };
  const df1 = groups.length - 1, df2 = all.length - groups.length;
  const F = between / df1 / (within / df2);
  return { ...result, test: 'anova', stat: F, df1, df2, p: fP(F, df1, df2) };
}

function chiSquare(a, b) {
  const observed = a.levels.map(() => b.levels.map(() => 0));
  let N = 0;
  for (let i = 0; i < a.n; i++) {
    if (a.cat[i] == null || b.cat[i] == null) continue;
    observed[a.levels.indexOf(a.cat[i])][b.levels.indexOf(b.cat[i])]++;
    N++;
  }
  const rowTotals = observed.map(sum);
  const colTotals = b.levels.map((_, j) => sum(observed.map((r) => r[j])));
  const rIdx = rowTotals.flatMap((t, i) => (t > 0 ? [i] : []));
  const cIdx = colTotals.flatMap((t, j) => (t > 0 ? [j] : []));
  if (N < 10 || rIdx.length < 2 || cIdx.length < 2) return none(t('pair.noTableData'));

  let chi = 0, small = 0, cells = 0;
  for (const i of rIdx) {
    for (const j of cIdx) {
      const expected = (rowTotals[i] * colTotals[j]) / N;
      chi += (observed[i][j] - expected) ** 2 / expected;
      cells++;
      if (expected < 5) small++;
    }
  }
  const df = (rIdx.length - 1) * (cIdx.length - 1);
  const V = Math.sqrt(chi / (N * Math.min(rIdx.length - 1, cIdx.length - 1)));
  return {
    kind: 'chi', a, b, observed, rIdx, cIdx, rowTotals, colTotals, N, chi, df, p: chiP(chi, df), V,
    strength: V, smallFraction: small / cells,
    rowLevels: rIdx.map((i) => a.levels[i]), colLevels: cIdx.map((j) => b.levels[j]),
  };
}

/** Analyze the relationship between two usable columns. Results are cached per column pair. */
export function analyzePair(a, b) {
  if (!cache.has(a)) cache.set(a, new WeakMap());
  if (cache.get(a).has(b)) return cache.get(a).get(b);

  let result;
  if (isNumeric(a) && isNumeric(b)) result = correlation(a, b);
  else if (isCategorical(a) && isCategorical(b)) result = chiSquare(a, b);
  else result = groupComparison(a, b);

  cache.get(a).set(b, result);
  return result;
}
