/**
 * Regression workbench: choose an outcome, predictors and (optionally) a method; read the model,
 * check its assumptions and compare specifications side by side.
 */
import { getSuggestions, isInformative } from '../../analysis/insights.js';
import { TYPE_BADGE } from '../labels.js';
import { histogram } from '../../charts/distribution.js';
import { forestPlot, rocChart } from '../../charts/model.js';
import { scatterPlot } from '../../charts/relation.js';
import { isUsable } from '../../data/columns.js';
import { t } from '../../i18n/index.js';
import { bdi, each, esc } from '../../lib/html.js';
import { CLUSTER_METHODS, METHODS, ROBUST_METHODS, defaultMethod, methodLabel, methodsFor } from '../../stats/methods.js';
import { analyzePair } from '../../stats/pair.js';
import { columnNamed, state, usableColumns } from '../../state.js';
import { Alert, Badge, Button, Card, Disclosure, EmptyState, Select, Switch, ToggleChip } from '../components.js';
import { typeLabel } from '../labels.js';
import { requestModel, specKey } from '../model-cache.js';
import { coefficientSpec, comparisonSpec } from '../../export/model-tables.js';
import { canDownload } from '../../lib/download.js';
import { exportPanel } from '../export-panel.js';
import { assumptionChecks, coefficientTable, comparisonTable, informationStats, interpretation, jointTestsTable, keyStats, methodRationale, modelSummary, seDescription, takeaways, verdict } from '../model-report.js';

const TAUS = [0.1, 0.25, 0.5, 0.75, 0.9];

/** Everyday methods estimate as soon as the selection changes; the rest wait for the user to press Run. */
const AUTO_RUN_METHODS = new Set(['ols', 'logit', 'probit']);

// ---------- spec ----------

const byNames = (names) => [...names].map(columnNamed).filter((c) => c && isUsable(c));

/** Translate UI state into the model specification understood by fitModel. */
export function currentSpec(outcome, method) {
  const reg = state.regression;
  const { a, b } = reg.interaction;
  const interaction = a && b && a !== b ? [columnNamed(a), columnNamed(b)].filter(Boolean) : null;
  return {
    y: outcome, xs: byNames(reg.xs), method, log: reg.log, robust: reg.robust, tau: reg.tau,
    entity: reg.entity ? columnNamed(reg.entity) : null,
    cluster: reg.cluster && CLUSTER_METHODS.has(method) ? columnNamed(reg.cluster) : null,
    endogenous: reg.endogenous, instruments: byNames(reg.instruments),
    squares: byNames(reg.squares), interaction: interaction?.length === 2 ? interaction : null,
  };
}

// ---------- controls ----------

const columnOptions = (columns) => columns.map((c) => ({ value: c.name, label: `${c.name} · ${typeLabel(c.type)}` }));
const chipsFor = (columns, selected, action, mark = () => '', isHidden = () => false) =>
  each(columns, (c) => ToggleChip({ label: bdi(c.name), pressed: selected.has(c.name), action, data: { name: c.name }, mark: mark(c), hidden: isHidden(c) }));

/** Chips whose name does not contain the search text are hidden (selected ones always stay visible). */
export const chipHidden = (query, selected) => (c) => Boolean(query) && !selected.has(c.name) && !c.name.toLowerCase().includes(query);

function advancedOptions(outcome, method) {
  const reg = state.regression, family = METHODS[method].family;
  const numericX = byNames(reg.xs).filter((c) => c.type === 'numeric' || c.type === 'ordinal');
  const interactionCols = byNames(reg.xs).filter((c) => c.type !== 'categorical');
  const none = { value: '', label: t('reg.none') };
  const blocks = [];

  const lpm = method === 'ols' && outcome.type === 'binary';
  const groupColumns = state.dataset.columns.filter((c) => c !== outcome && c.type !== 'empty' && c.type !== 'constant');
  if ((family === 'linear' || family === 'penalized') && !lpm) blocks.push(Switch({ id: 'opt-log', label: t('opt.log'), checked: reg.log, action: 'toggle-log' }));
  if (ROBUST_METHODS.has(method)) {
    blocks.push(Switch({ id: 'opt-robust', label: t('opt.robust'), checked: reg.robust || lpm, disabled: lpm || Boolean(reg.cluster && CLUSTER_METHODS.has(method)), action: 'toggle-robust' }));
    if (lpm) blocks.push(`<p class="muted small">${t('opt.robustForced')}</p>`);
  }
  if (CLUSTER_METHODS.has(method)) {
    blocks.push(Select({ id: 'opt-cluster', value: reg.cluster ?? '', options: [none, ...columnOptions(groupColumns)], action: 'set-cluster', label: t('opt.cluster') }));
    blocks.push(`<p class="muted small">${t('opt.clusterHelp')}</p>`);
  }
  if (method === 'quantile') blocks.push(Select({ id: 'opt-tau', value: reg.tau, options: TAUS.map((v) => ({ value: v, label: `τ = ${v}` })), action: 'set-tau', label: t('opt.tau') }));
  if (method === 'fe') {
    blocks.push(Select({ id: 'opt-entity', value: reg.entity ?? '', options: [none, ...columnOptions(groupColumns)], action: 'set-entity', label: t('opt.entity') }));
    blocks.push(`<p class="muted small">${t('opt.entityHelp')}</p>`);
  }
  if (method === 'iv') {
    const selected = byNames(reg.xs);
    const candidates = usableColumns().filter((c) => c !== outcome);
    blocks.push(`<div><span class="label">${t('opt.endogenous')}</span><div class="chips">${chipsFor(selected, reg.endogenous, 'toggle-endogenous')}</div></div>`);
    blocks.push(`<div><span class="label">${t('opt.instruments')}</span><div class="chips">${chipsFor(candidates.filter((c) => !reg.xs.has(c.name)), reg.instruments, 'toggle-instrument')}</div><p class="muted small">${t('opt.instrumentsHelp')}</p></div>`);
  }
  if (numericX.length) blocks.push(`<div><span class="label">${t('opt.squares')}</span><div class="chips">${chipsFor(numericX, reg.squares, 'toggle-square')}</div></div>`);
  if (interactionCols.length >= 2) {
    const opts = [none, ...columnOptions(interactionCols)];
    blocks.push(`<div class="row">${Select({ id: 'opt-int-a', value: reg.interaction.a ?? '', options: opts, action: 'set-interaction-a', label: t('opt.interaction') })}${Select({ id: 'opt-int-b', value: reg.interaction.b ?? '', options: opts, action: 'set-interaction-b', label: '×' })}</div>`);
  }
  return `<div class="stack">${blocks.join('')}</div>`;
}

function controls(outcome, method) {
  const reg = state.regression;
  const usable = usableColumns();
  const recommended = defaultMethod(outcome);
  const methodOptions = methodsFor(outcome).map((m) => ({ value: m.id, label: `${methodLabel(m.id)}${m.id === recommended ? ` ★ ${t('reg.recommended')}` : ''}` }));
  // predictors related to Y (★) come first; a search box filters the chips without redrawing the page
  const informative = new Set(usable.filter((c) => c !== outcome && isInformative(analyzePair(outcome, c))));
  const predictors = usable.filter((c) => c !== outcome).sort((a, b) => informative.has(b) - informative.has(a));
  const star = (c) => (informative.has(c) ? `<span class="chip-star" title="${t('reg.starHelp')}" aria-label="${t('reg.starHelp')}">★</span>` : '');
  const query = reg.search.trim().toLowerCase();
  const search = predictors.length > 8
    ? `<input type="search" id="predictor-search" class="input input-sm" data-filter-chips="predictors" placeholder="${t('reg.searchPredictors')}" value="${esc(reg.search)}" aria-label="${t('reg.searchPredictors')}">`
    : '';
  const presets = getSuggestions(state.dataset).slice(0, 3).map((s, i) =>
    `<button type="button" class="list-row" data-action="run-suggestion" data-index="${i}">${bdi(s.y.name)} ~ ${s.xs.map((x) => bdi(x.name)).join(' + ')}</button>`).join('');

  return Card({
    className: 'controls scroll-pane',
    scrollKey: 'controls',
    body: `<div class="stack">
      <div class="field-with-link">${Select({ id: 'regression-y', value: outcome.name, options: columnOptions(usable), action: 'regression-y', label: t('reg.outcome') })}${Button({ label: t('reg.changeOutcome'), variant: 'link', size: 'sm', action: 'choose-outcome-again' })}</div>
      ${Select({ id: 'regression-method', value: method, options: methodOptions, action: 'regression-method', label: t('reg.method') })}
      <p class="muted small">${methodRationale(method, outcome)}</p>
      <div><span class="label">${t('reg.predictors')}</span>${search}<div class="chips" data-chips="predictors">${chipsFor(predictors, reg.xs, 'toggle-predictor', star, chipHidden(query, reg.xs))}</div></div>
      <div class="row">${Button({ label: t('reg.pickStars'), variant: 'secondary', size: 'sm', action: 'select-informative' })}${Button({ label: t('reg.clear'), variant: 'ghost', size: 'sm', action: 'clear-predictors' })}</div>
      ${presets ? `<div><span class="label">${t('reg.presets')}</span><div class="stack tight">${presets}</div></div>` : ''}
      ${Disclosure(t('reg.advanced'), advancedOptions(outcome, method))}</div>`,
  });
}

// ---------- results ----------

function diagnostics(model) {
  const parts = [];
  if (model.roc) parts.push(Card({ title: t('chart.roc'), body: rocChart(model.roc) }));
  if (model.resid) {
    const actual = Array.from(model.actual), fitted = Array.from(model.fitted), resid = Array.from(model.resid);
    const bp = model.fit.bp ? ` ${t('diag.bp', { p: model.fit.bp.p < 0.001 ? '<0.001' : model.fit.bp.p.toFixed(3) })}` : '';
    parts.push(
      Card({ title: t('diag.actualVsFitted'), body: scatterPlot(fitted, actual, { xLabel: t('diag.fitted'), yLabel: t('diag.actual'), diagonal: true }) }),
      Card({ title: t('diag.residuals'), description: `${t('diag.residualsHelp')}${bp}`, body: scatterPlot(fitted, resid, { xLabel: t('diag.fitted'), yLabel: t('diag.residual'), zeroLine: true }) }),
      Card({ title: t('diag.residualDistribution'), body: histogram(resid, t('diag.residual')) }),
    );
  }
  return parts.length ? Disclosure(t('reg.diagnostics'), `<div class="grid grid-2">${parts.join('')}</div>`) : '';
}

/** Report in three levels: plain summary → details → specialist material (collapsed). */
function results(model) {
  if (model.error) return Alert({ tone: 'destructive', body: model.error });
  const effects = model.rows.filter((r) => r.meta && Number.isFinite(r.sb)).map((r) => ({ label: r.group ? `${r.group}: ${r.name}` : r.name, estimate: r.sb, lo: r.slo, hi: r.shi, p: r.p }));
  const checks = assumptionChecks(model);
  const flip = model.method === 'logit' || model.method === 'probit'
    ? `<p class="muted small">${t('reg.positiveLevel', { level: bdi(model.y.levels[1]) })} ${Button({ label: t('reg.flip'), variant: 'link', size: 'sm', action: 'flip-outcome' })}</p>` : '';
  const forestLabel = model.family === 'linear' || model.family === 'penalized' ? 'β' : t('chart.stdEffect');
  const level = (n) => `<span class="level">${n}</span>`;

  const result = Card({
    className: 'level-card coef-card',
    title: `${level(1)} ${t('sec.result')}`, description: t('coef.subtitle'),
    actions: `<div class="row">${Button({ label: t('exp.button'), variant: state.exportTarget === 'model' ? 'default' : 'outline', size: 'sm', action: 'toggle-export', data: { target: 'model' } })}${Button({ label: t('cmp.add'), variant: 'outline', size: 'sm', action: 'save-model' })}${canDownload('html') ? Button({ label: t('exp.report'), variant: 'outline', size: 'sm', action: 'download-report' }) : ''}</div>`,
    body: `<div class="stack">${verdict(model)}${state.exportTarget === 'model' ? exportPanel(coefficientSpec(model), 'model') : ''}${coefficientTable(model)}${flip}</div>`,
  });
  const meaning = Card({
    className: 'level-card',
    title: `${level(2)} ${t('sec.summary')}`, description: t('sec.summaryHelp'),
    body: `<div class="stack">${takeaways(model)}${Disclosure(t('reg.allEffects'), interpretation(model))}</div>`,
  });
  const specialist = Disclosure(`${level(3)} ${t('sec.specialist')} <span class="muted small">${t('sec.specialistHelp')}</span>`, `<div class="stack">
    <p class="muted">${modelSummary(model)}</p>
    <p class="muted small">${t('reg.seUsed', { se: seDescription(model) })}</p>
    <div class="grid grid-stats">${[...keyStats(model), ...informationStats(model)].join('')}</div>
    ${model.jointTests?.length ? Card({ title: t('joint.title'), description: t('joint.help'), body: jointTestsTable(model) }) : ''}
    ${checks ? Card({ title: t('reg.assumptions'), description: t('reg.assumptionsHelp'), body: checks }) : ''}
    ${effects.length ? Card({ title: t('reg.importance'), description: t('reg.importanceHelp'), body: forestPlot(effects, forestLabel) }) : ''}
    ${diagnostics(model)}</div>`);
  return `${result}${meaning}${specialist}`;
}

function comparison() {
  const saved = state.savedModels;
  if (!saved.length) return '';
  return Card({
    title: t('cmp.title'), description: t('cmp.description'),
    actions: Button({ label: t('exp.tableButton'), variant: state.exportTarget === 'comparison' ? 'default' : 'outline', size: 'sm', action: 'toggle-export', data: { target: 'comparison' } }),
    body: `<div class="stack">${state.exportTarget === 'comparison' ? exportPanel(comparisonSpec(saved), 'comparison') : ''}${comparisonTable(saved)}</div>`,
  });
}

/** Resolve defaults and build the model specification; null until the user has chosen an outcome. */
export function activeSpec() {
  const reg = state.regression;
  const outcome = columnNamed(reg.y);
  if (!outcome || !isUsable(outcome)) return null;
  reg.xs.delete(outcome.name);
  if (!reg.method || !METHODS[reg.method]?.applies(outcome)) reg.method = defaultMethod(outcome);
  return { outcome, method: reg.method, spec: currentSpec(outcome, reg.method) };
}

/** Remember that the user asked to run exactly this specification. */
export function requestRun() {
  const active = activeSpec();
  if (active) state.regression.runKey = specKey(active.spec);
}

/**
 * First step of the page: "what do you want to explain?". Likely outcomes (the last columns of a
 * table, numeric and binary first) are listed with the method that will be used.
 */
function outcomeChooser() {
  const order = { numeric: 0, binary: 1, ordinal: 2, categorical: 3 };
  const candidates = usableColumns().map((c, i) => ({ c, i })).sort((a, b) => order[a.c.type] - order[b.c.type] || b.i - a.i).map(({ c }) => c);
  const card = (c) => `<button type="button" class="outcome-card" data-action="choose-outcome" data-name="${esc(c.name)}">
      <b>${bdi(c.name)}</b>${Badge(typeLabel(c.type), TYPE_BADGE[c.type])}<span class="muted small">${methodLabel(defaultMethod(c))}</span></button>`;
  return Card({
    title: t('reg.chooseTitle'), description: t('reg.chooseHelp'),
    body: `<div class="grid grid-outcomes">${each(candidates, card)}</div>`,
  });
}

function runPrompt(method) {
  return Card({ body: `<div class="ondemand"><p class="muted">${t('reg.runPrompt', { method: methodLabel(method) })}</p>${Button({ label: t('reg.run'), action: 'run-model' })}</div>` });
}

export function renderRegression() {
  const usable = usableColumns();
  if (!usable.length) return EmptyState(t('reg.noVariables'));
  const reg = state.regression;

  const active = activeSpec();
  if (!active) return `${outcomeChooser()}${comparison()}`;
  const { outcome, method, spec } = active;

  // estimate only when the method is an everyday one, or the user pressed Run for this exact selection
  const mayRun = reg.xs.size > 0 && (AUTO_RUN_METHODS.has(method) || reg.runKey === specKey(spec));
  const request = mayRun ? requestModel(state.dataset, spec) : { model: null };
  state.lastModel = request.model ?? null;

  let body;
  if (request.pending) body = Card({ body: `<div class="computing"><div class="spinner"></div><p>${t('reg.computing')}</p></div>` });
  else if (request.model) body = results(request.model);
  else if (reg.xs.size > 0) body = runPrompt(method);
  else body = EmptyState(t('reg.pickPredictors'));

  return `<div class="regression-layout">
    ${controls(outcome, method)}
    <div class="stack scroll-pane results-pane" data-scroll-key="results">${body}${comparison()}</div></div>`;
}
