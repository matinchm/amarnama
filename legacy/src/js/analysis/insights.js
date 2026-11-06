/**
 * Automatic findings: data-quality notes, standout relationships and suggested regression models.
 * The app computes them while a file loads (behind the progress overlay), so the overview is complete when shown.
 * Results are memoized per dataset object, so replacing the dataset invalidates them.
 */
import { isUsable } from '../data/columns.js';
import { getLanguage, t } from '../i18n/index.js';
import { fmtPercent, pct } from '../lib/format.js';
import { bdi } from '../lib/html.js';
import { describe } from '../stats/descriptive.js';
import { fitModel } from '../stats/model.js';
import { analyzePair, strengthWord } from '../stats/pair.js';

const memo = new WeakMap();
/** Text-bearing results are cached per language; pure data results are shared by both languages. */
function memoized(dataset, key, compute, { perLanguage = false } = {}) {
  if (!memo.has(dataset)) memo.set(dataset, {});
  const store = memo.get(dataset);
  const slot = perLanguage ? `${key}:${getLanguage()}` : key;
  if (!(slot in store)) store[slot] = compute();
  return store[slot];
}


export const usableColumnsOf = (dataset) => dataset.columns.filter(isUsable);

/** Automatic analysis (findings, suggestions) looks at the most complete columns only, so wide files stay fast. */
const MAX_ANALYZED_COLUMNS = 30;
const MAX_OUTCOMES = 10;
function analysisPool(dataset) {
  const usable = usableColumnsOf(dataset);
  if (usable.length <= MAX_ANALYZED_COLUMNS) return usable;
  const keep = new Set([...usable].sort((a, b) => a.nMissing - b.nMissing).slice(0, MAX_ANALYZED_COLUMNS));
  return usable.filter((c) => keep.has(c));
}


/** A relationship is "worth modelling" if it is significant, non-trivial and not an (almost) duplicate or derived column such as x and x². */
export function isInformative(result) {
  return result.kind !== 'none' && result.p < 0.05 && result.strength > 0.1 && result.strength < 0.95;
}

/** Predictors with the strongest association to `outcome`, best first. */
export function rankPredictors(dataset, outcome, limit = 6) {
  return analysisPool(dataset)
    .filter((c) => c !== outcome)
    .map((column) => ({ column, result: analyzePair(outcome, column) }))
    .filter(({ result }) => isInformative(result))
    .sort((a, b) => b.result.strength - a.result.strength)
    .slice(0, limit)
    .map(({ column }) => column);
}

/**
 * Suggested regression models: one per numeric or binary outcome, ranked by fit.
 * Later columns get a small boost because outcomes usually sit at the end of a table.
 */
export function getSuggestions(dataset) {
  return memoized(dataset, 'suggestions', () => {
    const candidates = [];
    const outcomes = analysisPool(dataset).filter((c) => c.type === 'numeric' || c.type === 'binary').slice(-MAX_OUTCOMES);
    for (const outcome of outcomes) {
      const xs = rankPredictors(dataset, outcome, 5);
      if (!xs.length) continue;
      const model = fitModel({ y: outcome, xs });
      if (model.error) continue;
      const score = model.family === 'linear' ? model.fit.r2 : model.fit.pseudo;
      if (score > 0.03) candidates.push({ y: outcome, xs, score, method: model.method });
    }
    const last = Math.max(1, dataset.columns.length - 1);
    const rank = (s) => s.score * (0.4 + 0.6 * (dataset.columns.indexOf(s.y) / last));
    candidates.sort((a, b) => rank(b) - rank(a));

    // drop mirror-image models (A explained by B, and B explained by A)
    const kept = [];
    for (const s of candidates) {
      if (!kept.some((k) => k.xs.includes(s.y) && s.xs.includes(k.y))) kept.push(s);
    }
    return kept.slice(0, 6);
  });
}

/** Most significant pairwise relationships across all usable columns. */
export function getRelations(dataset) {
  return memoized(dataset, 'relations', () => {
    const cols = analysisPool(dataset);
    const found = [];
    for (let i = 0; i < cols.length; i++) {
      for (let j = i + 1; j < cols.length; j++) {
        const result = analyzePair(cols[i], cols[j]);
        if (result.kind !== 'none' && result.p < 0.01 && result.strength >= 0.15) found.push({ a: cols[i], b: cols[j], result });
      }
    }
    return found.sort((x, y) => y.result.strength - x.result.strength).slice(0, 10);
  });
}

/** One-sentence (HTML) description of a relationship. */
export function describeRelation({ a, b, result }) {
  const strength = strengthWord(result.strength);
  if (result.kind === 'corr') {
    return t('rel.corr', { a: bdi(a.name), b: bdi(b.name), strength, direction: t(result.r > 0 ? 'dir.positive' : 'dir.negative') });
  }
  if (result.kind === 'group') return t('rel.group', { num: bdi(result.num.name), cat: bdi(result.cat.name), strength });
  return t('rel.chi', { a: bdi(a.name), b: bdi(b.name), strength });
}

/** Data-quality notes (missing values, skew, ignored columns) as `{ text, tone }`. Cheap: no pairwise analysis. */
export function getQualityNotes(dataset) {
  return memoized(dataset, 'quality', () => {
    const notes = [];
    const usable = usableColumnsOf(dataset);

    const gappy = dataset.columns.filter((c) => c.nMissing / c.n > 0.05).sort((a, b) => b.nMissing - a.nMissing);
    if (gappy.length) {
      const list = gappy.slice(0, 4).map((c) => `${bdi(c.name)} (${fmtPercent(pct(c.nMissing, c.n))})`).join(', ');
      notes.push({ tone: 'warning', text: t('ins.missing', { list }) });
    }
    const skewed = usable.filter((c) => c.type === 'numeric' && Math.abs(describe(c.num).skew) > 1.2);
    if (skewed.length) notes.push({ tone: 'warning', text: t('ins.skewed', { list: skewed.slice(0, 3).map((c) => bdi(c.name)).join(', ') }) });
    const ignored = dataset.columns.filter((c) => !isUsable(c));
    if (ignored.length) notes.push({ tone: 'info', text: t('ins.ignored', { list: ignored.map((c) => bdi(c.name)).join(', ') }) });
    return notes;
  }, { perLanguage: true });
}
