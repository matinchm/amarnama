/**
 * Design-matrix construction shared by all regression methods.
 * A "predictor" is { name, values: Float64Array (NaN = missing), meta } where meta describes where it came from:
 *   { kind: 'numeric' | 'dummy' | 'term', source: column, reference?, level? }
 */
import { isUsable } from '../data/columns.js';

/** One predictor per numeric column, one dummy per non-reference level of categorical columns. */
export function buildPredictors(columns, outcome) {
  const predictors = [];
  for (const col of columns) {
    if (col === outcome || !isUsable(col)) continue;
    if (col.type === 'numeric' || col.type === 'ordinal') {
      predictors.push({ name: col.name, values: col.num, meta: { source: col, kind: 'numeric' } });
    } else if (col.type === 'binary') {
      predictors.push({
        name: `${col.name} = ${col.levels[1]}`, values: col.num,
        meta: { source: col, kind: 'dummy', reference: col.levels[0], level: col.levels[1] },
      });
    } else {
      const [reference, ...others] = col.levels;   // most frequent level is the reference
      for (const level of others) {
        const values = Float64Array.from(col.cat, (c) => (c == null ? NaN : c === level ? 1 : 0));
        predictors.push({ name: `${col.name} = ${level}`, values, meta: { source: col, kind: 'dummy', reference, level } });
      }
    }
  }
  return predictors;
}

/** Squared terms and one optional interaction between two numeric/binary columns. */
export function buildTerms({ squares = [], interaction = null }) {
  const terms = squares.map((col) => ({
    name: `${col.name}²`, values: col.num.map((v) => v * v), meta: { source: col, kind: 'term', term: 'square' },
  }));
  if (interaction) {
    const [a, b] = interaction;
    terms.push({ name: `${a.name} × ${b.name}`, values: a.num.map((v, i) => v * b.num[i]), meta: { source: a, kind: 'term', term: 'interaction', other: b } });
  }
  return terms;
}

/** Rows (indexes) where every given array has a finite value. */
export function completeRows(arrays) {
  const rows = [];
  const n = arrays[0].length;
  for (let i = 0; i < n; i++) if (arrays.every((a) => Number.isFinite(a[i]))) rows.push(i);
  return rows;
}

/** Restrict an array to the given rows. */
export const takeRows = (values, rows) => Float64Array.from(rows, (i) => values[i]);

/** Encode group keys (entity or cluster IDs) as consecutive integers. */
export function encodeGroups(keys) {
  const index = new Map();
  const groups = Int32Array.from(keys, (key) => {
    if (!index.has(key)) index.set(key, index.size);
    return index.get(key);
  });
  return { groups, count: index.size };
}

/** Group key (string) of every row of a column; null when the cell is missing. */
export const groupKeys = (column) => column.raw.map((v) => (v == null || v === '' ? null : String(v)));
