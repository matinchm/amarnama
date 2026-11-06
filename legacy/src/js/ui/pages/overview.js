/** Overview: dataset at a glance, descriptive statistics, data quality, and on-demand findings and suggested models. */
import { describeRelation, getQualityNotes, getRelations, getSuggestions } from '../../analysis/insights.js';
import { isUsable } from '../../data/columns.js';
import { t } from '../../i18n/index.js';
import { fmt, fmtPercent, pct } from '../../lib/format.js';
import { bdi, each, esc } from '../../lib/html.js';
import { methodLabel } from '../../stats/methods.js';
import { state } from '../../state.js';
import { descriptiveRows, descriptiveSpec } from '../../export/descriptives.js';
import { Alert, Badge, Button, Card, EmptyState, Stat, Table } from '../components.js';
import { exportPanel } from '../export-panel.js';
import { TYPE_BADGE, typeLabel } from '../labels.js';

function suggestionCard(s, index) {
  const metric = s.method === 'ols' ? 'R²' : t('stat.pseudoR2');
  return `<div class="card suggestion">
    <div>${Badge(methodLabel(s.method), 'outline')}</div>
    <p>${t('ov.suggestionText', { y: bdi(s.y.name), xs: s.xs.map((x) => bdi(x.name)).join(', ') })}</p>
    <div class="meter"><span class="muted small">${metric} <span class="num">${fmt(s.score, 2)}</span></span><div class="meter-bar"><i style="width:${Math.round(Math.min(1, s.score) * 100)}%"></i></div></div>
    ${Button({ label: t('ov.runModel'), action: 'run-suggestion', data: { index } })}</div>`;
}

/** The standard empirical workflow as three entry points. */
function workflow() {
  const step = (n, attrs, key) => `<button type="button" class="step" ${attrs}><span class="step-number">${n}</span><span><b>${t(`flow.${key}.title`)}</b><br><span class="muted small">${t(`flow.${key}.text`)}</span></span></button>`;
  return `<div class="grid grid-steps">${step(1, 'data-action="open-variables"', 'explore')}${step(2, 'data-action="tab" data-id="pair"', 'relate')}${step(3, 'data-action="tab" data-id="regression"', 'model')}</div>`;
}

/** Descriptive statistics ("Table 1"); categorical variables get their own short table. */
function descriptives(ds) {
  const rows = descriptiveRows(ds);
  const numeric = rows.filter((r) => !r.categorical);
  const categorical = rows.filter((r) => r.categorical);
  const name = (r) => `<button type="button" class="link-btn" data-action="select-variable" data-name="${esc(r.col.name)}">${bdi(r.col.name)}</button>`;
  const numericTable = numeric.length ? Table({
    columns: [{ label: t('col.variable') }, { label: t('col.type') }, { label: 'N', numeric: true }, { label: t('col.mean'), numeric: true, strong: true }, { label: t('col.sd'), numeric: true }, { label: 'Min', numeric: true }, { label: t('stat.median'), numeric: true }, { label: 'Max', numeric: true }],
    rows: numeric.map((r) => ({ cells: [name(r), Badge(typeLabel(r.col.type), TYPE_BADGE[r.col.type]), r.n.toLocaleString('en-US'), r.binary ? `${fmt(r.mean, 3)} <span class="muted small">(${fmtPercent(fmt(r.mean * 100, 3))} ${bdi(r.col.levels[1])})</span>` : fmt(r.mean), fmt(r.sd), fmt(r.min), fmt(r.median), fmt(r.max)] })),
  }) : '';
  const categoricalTable = categorical.length ? Table({
    columns: [{ label: t('col.variable') }, { label: 'N', numeric: true }, { label: t('col.levels'), numeric: true }, { label: t('col.mostCommon') }],
    rows: categorical.map((r) => ({ cells: [name(r), r.n.toLocaleString('en-US'), r.levels, `${bdi(r.top)} <span class="muted small">(${fmtPercent(Math.round(r.topShare * 100))})</span>`] })),
  }) : '';
  return `<div class="stack">${state.exportTarget === 'descriptives' ? exportPanel(descriptiveSpec(ds), 'descriptives') : ''}<div class="coef-table">${numericTable}</div>${categoricalTable}</div>`;
}

/** Standout relationships (computed while the file loads, behind the progress overlay). */
function relationsBody(ds) {
  const relations = getRelations(ds).slice(0, 5);
  if (!relations.length) return EmptyState(t('pair.noRelations'));
  return `<div class="stack">${each(relations, (rel) => Alert({
    tone: 'success', body: describeRelation(rel),
    action: Button({ label: t('ov.view'), variant: 'link', size: 'sm', action: 'open-pair', data: { a: rel.a.name, b: rel.b.name } }),
  }))}</div>`;
}

/** Suggested models (also computed while the file loads). */
function suggestionsBody(ds) {
  const suggestions = getSuggestions(ds).slice(0, 3);
  return suggestions.length ? `<div class="grid grid-cards">${each(suggestions, suggestionCard)}</div>` : EmptyState(t('ov.noSuggestions'));
}

export function renderOverview() {
  const ds = state.dataset;
  const cells = ds.rowCount * ds.columns.length;
  const missing = ds.columns.reduce((sum, c) => sum + c.nMissing, 0);
  const notes = getQualityNotes(ds);

  const sample = ds.isSample ? Alert({ tone: 'info', body: t('ov.sampleNotice') }) : '';
  const quality = notes.length ? `<div class="stack">${each(notes, (n) => Alert({ tone: n.tone, body: n.text }))}</div>` : `<p class="muted">${t('ov.noFindings')}</p>`;

  return `${sample}
  <div class="grid grid-stats">
    ${Stat({ label: t('ov.rows'), value: ds.rowCount.toLocaleString('en-US') })}
    ${Stat({ label: t('ov.variables'), value: ds.columns.length, hint: t('ov.usable', { count: ds.columns.filter(isUsable).length }) })}
    ${Stat({ label: t('ov.completeness'), value: fmtPercent(pct(cells - missing, cells)), hint: t('ov.emptyCells', { count: missing.toLocaleString('en-US') }) })}
  </div>
  ${ds.isSample && !state.workflowDismissed ? Card({ title: t('ov.workflow'), description: t('ov.workflowHelp'), actions: Button({ label: t('ov.hideWorkflow'), variant: 'ghost', size: 'sm', action: 'dismiss-workflow' }), body: workflow() }) : ''}
  ${Card({
    title: t('desc.title'), description: t('desc.help'),
    actions: Button({ label: t('exp.tableButton'), variant: state.exportTarget === 'descriptives' ? 'default' : 'outline', size: 'sm', action: 'toggle-export', data: { target: 'descriptives' } }),
    body: descriptives(ds),
  })}
  ${Card({ title: t('ov.quality'), description: t('ov.qualityHelp'), body: quality })}
  ${Card({ title: t('ov.standout'), description: t('ov.standoutHelp'), body: relationsBody(ds) })}
  ${Card({ title: t('ov.suggested'), description: t('ov.suggestedHelp'), body: suggestionsBody(ds) })}`;
}
