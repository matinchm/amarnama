/**
 * Descriptive statistics ("Table 1"): one row per numeric, ordinal or binary variable
 * (binary variables report the share of the positive level as the mean), plus categorical summaries.
 */
import { isUsable } from '../data/columns.js';
import { fmt } from '../lib/format.js';
import { describe } from '../stats/descriptive.js';
import { cell } from './tables.js';

/** Summary statistics per variable, as plain objects (shared by the page and the export). */
export function descriptiveRows(dataset) {
  return dataset.columns.filter(isUsable).map((col) => {
    if (col.type === 'categorical') {
      const top = [...col.levels].sort((a, b) => (col.counts[b] || 0) - (col.counts[a] || 0))[0];
      const n = col.n - col.nMissing;
      return { col, n, categorical: true, levels: col.levels.length, top, topShare: (col.counts[top] || 0) / n };
    }
    const d = describe(col.num);
    return { col, n: d.n, mean: d.mean, sd: d.sd, min: d.min, median: d.median, max: d.max, binary: col.type === 'binary' };
  });
}

/** Export spec (English labels) for the descriptive-statistics table. */
export function descriptiveSpec(dataset) {
  const rows = descriptiveRows(dataset).filter((r) => !r.categorical);
  const num = (v) => cell(fmt(v, 4), v);
  return {
    title: `Descriptive statistics: ${dataset.name}`, sheetName: 'Descriptives',
    columns: [{ label: 'Variable', align: 'left' }, { label: 'N' }, { label: 'Mean' }, { label: 'Std. dev.' }, { label: 'Min' }, { label: 'Median' }, { label: 'Max' }],
    rows: rows.map((r) => [cell(r.binary ? `${r.col.name} (= ${r.col.levels[1]})` : r.col.name), cell(String(r.n), r.n), num(r.mean), num(r.sd), num(r.min), num(r.median), num(r.max)]),
    notes: ['Binary variables: the mean is the share of the level shown in parentheses.'],
  };
}
