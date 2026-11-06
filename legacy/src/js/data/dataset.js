/** Turning a table of cells into a dataset of typed columns. */
import { t } from '../i18n/index.js';
import { buildColumn } from './columns.js';

const isBlank = (v) => v === null || v === undefined || String(v).trim() === '';

/** Header names: fill blanks and make duplicates unique. */
function cleanHeaders(headerRow) {
  const seen = {};
  return headerRow.map((h, i) => {
    const name = isBlank(h) ? t('data.defaultColumn', { i: i + 1 }) : String(h).trim();
    seen[name] = (seen[name] || 0) + 1;
    return seen[name] > 1 ? `${name}_${seen[name]}` : name;
  });
}

/**
 * @param {Array[]} rows  first row = column names
 * @param {string} name   display name (file name)
 * @param {boolean} isSample
 */
export function buildDataset(rows, name, isSample = false) {
  const headers = cleanHeaders(rows[0] ?? []);
  const body = rows.slice(1).filter((r) => r && r.some((v) => !isBlank(v)));
  const columns = headers
    .map((h, j) => buildColumn(h, body.map((r) => (r[j] === undefined ? null : r[j]))))
    .filter((c) => c.type !== 'empty');
  return { name, rowCount: body.length, columns, isSample };
}

/** Replace one column (e.g. after the user changes its type) and return a new dataset object. */
export function replaceColumn(dataset, index, column) {
  const columns = dataset.columns.slice();
  columns[index] = column;
  return { ...dataset, columns };
}
