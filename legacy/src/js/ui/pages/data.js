/** Raw data preview with search (first 100 matching rows). */
import { bdi, esc } from '../../lib/html.js';
import { state } from '../../state.js';
import { t } from '../../i18n/index.js';
import { canDownload } from '../../lib/download.js';
import { Button, Card } from '../components.js';

const PREVIEW_ROWS = 100;

function formatCell(value) {
  if (value === null || value === undefined) return '<span class="muted">—</span>';
  if (value instanceof Date) return value.toISOString().slice(0, 10);
  return esc(value);
}

/** Table HTML only, so searching can refresh it without redrawing the whole page. */
export function dataTable() {
  const { columns, rowCount } = state.dataset;
  const query = state.search.trim().toLowerCase();
  const rows = [];
  for (let i = 0; i < rowCount && rows.length < PREVIEW_ROWS; i++) {
    const row = columns.map((c) => c.raw[i]);
    if (!query || row.some((v) => String(v ?? '').toLowerCase().includes(query))) rows.push(row);
  }
  const head = columns.map((c) => `<th>${bdi(c.name)}</th>`).join('');
  const body = rows.map((r) => `<tr>${r.map((v) => `<td class="${typeof v === 'number' ? 'num-col' : ''}">${formatCell(v)}</td>`).join('')}</tr>`).join('');
  return `<table class="table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

export function renderData() {
  const search = `<input type="search" id="data-search" class="input" placeholder="${t('data.search')}" value="${esc(state.search)}" aria-label="${t('data.search')}">`;
  return Card({
    title: t('data.title'),
    description: t('data.showing', { shown: PREVIEW_ROWS, total: state.dataset.rowCount.toLocaleString('en-US') }),
    actions: `<div class="row">${search}${canDownload('xlsx') ? Button({ label: t('data.download'), variant: 'outline', size: 'sm', action: 'download-data' }) : ''}</div>`,
    body: `<div class="table-wrap tall" id="data-table">${dataTable()}</div>`,
  });
}
