/**
 * "Variables" sidebar. Top: the selected variable — its type (changeable) and a quick profile.
 * Below: a compact list of all variables with their detected type. Docked by default; can float.
 */
import { isUsable } from '../data/columns.js';
import { barChart, histogram } from '../charts/distribution.js';
import { t } from '../i18n/index.js';
import { fmt, fmtPercent, pct } from '../lib/format.js';
import { bdi, each, esc } from '../lib/html.js';
import { describe } from '../stats/descriptive.js';
import { state } from '../state.js';
import { Badge, Select } from './components.js';
import { TYPE_BADGE, typeLabel, typeOverrides } from './labels.js';

function variableRow(col, selected) {
  const missing = col.nMissing ? `<span class="muted small" title="${t('tw.missing')}">${fmtPercent(pct(col.nMissing, col.n))}</span>` : '';
  return `<li><button type="button" class="variable-row ${selected ? 'is-selected' : ''}" data-action="select-variable" data-name="${esc(col.name)}" aria-pressed="${selected}">
    <span class="variable-name">${bdi(col.name)}</span>
    <span class="variable-meta">${missing}${Badge(typeLabel(col.type), TYPE_BADGE[col.type])}</span></button></li>`;
}

/** Key statistics plus the distribution of the selected variable. */
function profile(col) {
  if (col.type === 'numeric' || col.type === 'ordinal') {
    const d = describe(col.num);
    if (!d) return '';
    const rows = [['N', d.n.toLocaleString('en-US')], [t('col.mean'), fmt(d.mean)], [t('col.sd'), fmt(d.sd)], ['Min', fmt(d.min)], [t('stat.median'), fmt(d.median)], ['Max', fmt(d.max)]];
    const stats = each(rows, ([label, value]) => `<div class="kv"><span class="muted">${label}</span><span class="num">${value}</span></div>`);
    return `<div class="kv-grid">${stats}</div>${col.type === 'numeric' ? histogram(col.num, col.name) : ''}`;
  }
  if (col.levels.length) {
    const items = col.levels.map((l) => ({ label: l, value: col.counts[l] || 0, text: `${col.counts[l] || 0} (${fmtPercent(pct(col.counts[l] || 0, col.n - col.nMissing))})` })).sort((a, b) => b.value - a.value);
    const note = col.type === 'binary' ? `<p class="muted small">${t('tw.binaryNote', { positive: bdi(col.levels[1]), reference: bdi(col.levels[0]) })}</p>` : '';
    return barChart(items, { labelWidth: 100 }) + note;
  }
  return `<p class="muted small">${t('tw.noProfile')}</p>`;
}

function inspector(col) {
  return `<section class="tw-profile">
    <div class="tw-profile-head"><h3 class="tw-profile-title">${bdi(col.name)}</h3>${Badge(typeLabel(col.type), TYPE_BADGE[col.type])}</div>
    <div class="tw-type" data-name="${esc(col.name)}">${Select({ id: 'variable-type', value: col.forced, options: typeOverrides(), action: 'column-type', label: t('tw.typeLabel'), compact: true })}</div>
    ${profile(col)}</section>`;
}

export function renderToolWindow() {
  const ds = state.dataset;
  if (!ds) return '';
  const selected = ds.columns.find((c) => c.name === state.selectedVariable) ?? ds.columns.find(isUsable) ?? ds.columns[0];
  const floating = state.toolWindow.floating;
  return `<header class="tw-header" data-drag-handle>
      <h2 class="tw-title">${t('tw.title')} <span class="muted small">${ds.columns.length}</span></h2>
      <div class="tw-actions">
        <button type="button" class="icon-btn" data-action="float-tool-window" title="${floating ? t('tw.dock') : t('tw.float')}" aria-label="${floating ? t('tw.dock') : t('tw.float')}">${floating ? '⤓' : '⧉'}</button>
        <button type="button" class="icon-btn" data-action="close-tool-window" title="${t('tw.close')}" aria-label="${t('tw.close')}">✕</button>
      </div>
    </header>
    <div class="tw-body">
      ${inspector(selected)}
      <ul class="variable-list" aria-label="${t('tw.title')}">${each(ds.columns, (c) => variableRow(c, c === selected))}</ul>
    </div>`;
}
