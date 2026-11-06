/**
 * Turns a fitted model into report pieces: headline sentence, key figures, coefficient table,
 * plain-language interpretation, assumption checks and a comparison snapshot.
 * Everything language-dependent goes through t().
 */
import { fmt, fmtP, fmtPercent, stars } from '../lib/format.js';
import { bdi, each, esc } from '../lib/html.js';
import { describe } from '../stats/descriptive.js';
import { t } from '../i18n/index.js';
import { methodLabel, usesTStatistic } from '../stats/methods.js';
import { Alert, Badge, Button, Stat, Table } from './components.js';

const sigWord = (p) => (p < 0.05 ? t('word.significant') : t('word.notSignificant'));
const pctText = (x) => fmtPercent(fmt(x, 3));

// ---------- headline ----------

export function modelSummary(model) {
  const y = bdi(model.y.name), f = model.fit, method = methodLabel(model.method);
  switch (model.method) {
    case 'ols': return t('sum.ols', { y, r2: pctText(f.r2 * 100), sig: sigWord(f.pF) });
    case 'quantile': return t('sum.quantile', { y, tau: f.tau, pseudo: fmt(f.pseudo, 3) });
    case 'fe': return t('sum.fe', { y, groups: f.groups, r2: fmt(f.r2, 3) });
    case 'iv': return t('sum.iv', { y, f: fmt(f.firstStageF, 3) });
    case 'lasso': case 'ridge': return t('sum.penalized', { method, selected: f.selected, total: f.total, lambda: fmt(f.lambda, 3), r2: fmt(f.r2, 3) });
    case 'logit': case 'probit': return t('sum.binary', { method, y, level: bdi(model.y.levels[1]), sig: sigWord(f.pLR), acc: pctText(f.acc * 100), base: pctText(f.base * 100) });
    case 'poisson': case 'negbin': return t('sum.count', { method, y, sig: sigWord(f.pLR), pseudo: fmt(f.pseudo, 3) });
    case 'ologit': return t('sum.ordinal', { y, sig: sigWord(f.pLR), acc: pctText(f.acc * 100), base: pctText(f.base * 100) });
    default: return t('sum.multinomial', { y, ref: bdi(model.reference), sig: sigWord(f.pLR), acc: pctText(f.acc * 100), base: pctText(f.base * 100) });
  }
}

/** Short explanation of why this method suits the outcome (shown under the method selector). */
export function methodRationale(method, outcome) {
  const key = method === 'ols' && outcome.type === 'binary' ? 'why.lpm' : `why.${method}`;
  return t(key, { y: bdi(outcome.name) });
}

/** How the standard errors were computed, in the UI language. */
export function seDescription(model) {
  if (model.seType === 'cluster') return model.cluster ? t('se.cluster', { name: model.cluster.name, count: model.cluster.count }) : t('se.entity');
  return t(`se.${model.seType === 'cluster' ? 'entity' : model.seType}`);
}

// ---------- plain-language takeaways (level 1 of the report) ----------

/** One word for how well the model fits: weak | modest | good | strong. */
function fitQuality(model) {
  const f = model.fit;
  if (model.family === 'binary') return f.auc >= 0.8 ? 'strong' : f.auc >= 0.7 ? 'good' : f.auc >= 0.6 ? 'modest' : 'weak';
  const score = f.r2 ?? f.pseudo;
  if (model.family === 'linear' || model.family === 'penalized') return score >= 0.6 ? 'strong' : score >= 0.3 ? 'good' : score >= 0.1 ? 'modest' : 'weak';
  return score >= 0.2 ? 'strong' : score >= 0.1 ? 'good' : score >= 0.03 ? 'modest' : 'weak';
}

function overallSentence(model) {
  const f = model.fit, quality = t(`take.fit.${fitQuality(model)}`), y = bdi(model.y.name);
  if (model.family === 'linear') return t('take.overall.linear', { quality, y, pct: pctText((f.r2 ?? 0) * 100) });
  if (model.family === 'binary') return t('take.overall.binary', { quality, acc: pctText(f.acc * 100), base: pctText(f.base * 100), auc: fmt(f.auc, 2) });
  if (model.family === 'penalized') return t('take.overall.penalized', { method: methodLabel(model.method), selected: f.selected, total: f.total, r2: fmt(f.r2, 2) });
  return t('take.overall.other', { quality, pseudo: fmt(f.pseudo, 2) });
}

/** The few predictors that matter most, with a relative-size bar and a plain sentence each. */
function whatMatters(model) {
  const predictors = model.rows.filter((r) => r.meta && Number.isFinite(r.sb) && (model.family === 'penalized' ? r.selected : r.p < 0.05));
  const top = predictors.sort((a, b) => Math.abs(b.sb) - Math.abs(a.sb)).slice(0, 3);
  if (!top.length) return `<p class="muted">${t('take.noneSignificant')}</p>`;
  const peak = Math.abs(top[0].sb) || 1;
  return `<ol class="matters">${each(top, (r, i) => `<li class="matter">
    <span class="matter-rank">${i + 1}</span>
    <div class="matter-body"><p>${interpretRow(r, model)}</p>
      <div class="matter-scale"><span class="matter-dir ${r.b > 0 ? 'is-up' : 'is-down'}" aria-label="${t(r.b > 0 ? 'dir.positive' : 'dir.negative')}">${r.b > 0 ? '▲' : '▼'}</span>
      <div class="matter-meter" aria-hidden="true"><i class="${r.b > 0 ? 'is-up' : 'is-down'}" style="width:${Math.max(6, Math.round((Math.abs(r.sb) / peak) * 100))}%"></i></div></div></div></li>`)}</ol>`;
}

/** Things to be careful about: model warnings plus failed assumption checks. */
function watchOut(model) {
  const failed = (model.checks ?? []).filter((c) => c.status === 'warn').map((c) => t(`check.${c.id}.warn`, { value: fmt(c.value, 3) }));
  const items = [...model.warnings.filter((w) => !w.includes('{')), ...failed];
  if (!items.length) return `<p class="muted">${t('take.allGood')}</p>`;
  return `<ul class="checks">${each(items.slice(0, 4), (text) => `<li class="check check-warn"><span class="check-icon" aria-hidden="true">!</span><span>${text}</span></li>`)}</ul>`;
}

/** One or two concrete next steps an econometrician would try. */
function nextSteps(model) {
  const steps = [];
  if (model.fit.bp && model.fit.bp.p < 0.05 && !model.robust) steps.push({ text: t('hint.robust'), action: 'enable-robust', label: t('reg.enable') });
  if (model.method === 'poisson' && model.fit.dispersion > 1.5) steps.push({ text: t('hint.negbin'), action: 'use-method', data: { method: 'negbin' }, label: t('hint.try') });
  if (model.method === 'ols' && !model.log && model.actual && describe(model.actual)?.skew > 1.2) steps.push({ text: t('hint.log'), action: 'enable-log', label: t('hint.try') });
  if (fitQuality(model) === 'weak') steps.push({ text: t('hint.weak') });
  steps.push({ text: t('hint.compare') });
  return `<ul class="hints">${each(steps.slice(0, 3), (s) => `<li><span>${s.text}</span>${s.action ? Button({ label: s.label, variant: 'link', size: 'sm', action: s.action, data: s.data }) : ''}</li>`)}</ul>`;
}

/** One-line verdict on the model as a whole (sits right above the coefficient table). */
export const verdict = (model) => Alert({ tone: fitQuality(model) === 'weak' ? 'warning' : 'info', body: overallSentence(model) });

/** Plain-language explanation: what matters most, what to be careful about, what to try next. */
export function takeaways(model) {
  return `<div class="stack">
    <div><h4 class="take-title">${t('take.matters')}</h4><p class="muted small">${t('take.mattersHelp')}</p>${whatMatters(model)}</div>
    <div><h4 class="take-title">${t('take.watch')}</h4>${watchOut(model)}</div>
    <div><h4 class="take-title">${t('take.next')}</h4>${nextSteps(model)}</div></div>`;
}

// ---------- key figures ----------

export function keyStats(model) {
  const f = model.fit, n = Stat({ label: t('stat.n'), value: model.n, hint: t('stat.predictors', { count: new Set(model.rows.filter((r) => r.meta).map((r) => r.name)).size }) });
  switch (model.method) {
    case 'ols': return [Stat({ label: 'R²', value: fmt(f.r2, 3), hint: t('stat.adjusted', { value: fmt(f.adj, 3) }) }), Stat({ label: t('stat.modelP'), value: fmtP(f.pF), hint: `F = ${fmt(f.F, 3)}` }), n];
    case 'quantile': return [Stat({ label: t('stat.pseudoR2'), value: fmt(f.pseudo, 3) }), Stat({ label: 'τ', value: f.tau }), n];
    case 'fe': return [Stat({ label: t('stat.withinR2'), value: fmt(f.r2, 3) }), Stat({ label: t('stat.entities'), value: f.groups }), n];
    case 'iv': return [Stat({ label: 'R²', value: fmt(f.r2, 3) }), Stat({ label: t('stat.firstStageF'), value: fmt(f.firstStageF, 3), hint: f.firstStageF >= 10 ? t('stat.strongInstruments') : t('stat.weakInstruments') }), n];
    case 'lasso': case 'ridge': return [Stat({ label: 'λ', value: fmt(f.lambda, 3) }), Stat({ label: t('stat.cvError'), value: fmt(f.cvMse, 3) }), Stat({ label: t('stat.selected'), value: `${f.selected}/${f.total}` })];
    case 'logit': case 'probit': return [Stat({ label: t('stat.pseudoR2'), value: fmt(f.pseudo, 3), hint: `p = ${fmtP(f.pLR)}` }), Stat({ label: 'AUC', value: fmt(f.auc, 3), hint: f.auc > 0.8 ? t('stat.aucGood') : f.auc > 0.7 ? t('stat.aucOk') : t('stat.aucWeak') }), Stat({ label: t('stat.n'), value: model.n, hint: t('stat.events', { count: f.events }) })];
    case 'poisson': return [Stat({ label: t('stat.pseudoR2'), value: fmt(f.pseudo, 3), hint: `p = ${fmtP(f.pLR)}` }), Stat({ label: t('stat.dispersion'), value: fmt(f.dispersion, 3), hint: f.dispersion > 1.5 ? t('stat.overdispersed') : t('stat.dispersionOk') }), n];
    case 'negbin': return [Stat({ label: t('stat.pseudoR2'), value: fmt(f.pseudo, 3), hint: `p = ${fmtP(f.pLR)}` }), Stat({ label: 'α', value: fmt(f.alpha, 3), hint: t('stat.alphaHint') }), n];
    default: return [Stat({ label: t('stat.pseudoR2'), value: fmt(f.pseudo, 3), hint: `p = ${fmtP(f.pLR)}` }), Stat({ label: t('stat.accuracy'), value: fmtPercent(fmt(f.acc * 100, 3)), hint: t('stat.baseline', { value: fmtPercent(fmt(f.base * 100, 3)) }) }), n];
  }
}

/** Log-likelihood, AIC and BIC (lower AIC/BIC = better trade-off between fit and complexity). */
export function informationStats(model) {
  const f = model.fit;
  if (f.aic === undefined) return [];
  return [
    Stat({ label: t('stat.loglik'), value: fmt(f.logLik, 6) }),
    Stat({ label: 'AIC', value: fmt(f.aic, 6), hint: t('stat.icHint') }),
    Stat({ label: 'BIC', value: fmt(f.bic, 6), hint: t('stat.icHint') }),
  ];
}

/** Joint Wald tests for categorical variables ("does city matter at all?"). */
export function jointTestsTable(model) {
  if (!model.jointTests?.length) return '';
  const rows = model.jointTests.map((j) => ({ cells: [bdi(j.name), `${j.test}(${j.q}${j.test === 'F' ? `, ${model.cluster ? model.cluster.count - 1 : model.fit.df2}` : ''})`, fmt(j.stat, 4), `${fmtP(j.p)} ${stars(j.p)}`, j.p < 0.05 ? Badge(t('word.significantPlain'), 'success') : Badge(t('word.notSignificantPlain'), 'secondary')] }));
  return Table({ columns: [{ label: t('col.variable') }, { label: t('joint.test') }, { label: t('joint.stat'), numeric: true }, { label: 'p', numeric: true }, { label: '' }], rows });
}

// ---------- coefficient table ----------

export function coefficientTable(model) {
  if (model.family === 'penalized') {
    const rows = model.rows.map((r) => ({
      cells: [bdi(r.name), fmt(r.b), r.meta ? fmt(r.sb, 3) : '', r.meta ? Badge(r.selected ? t('word.kept') : t('word.dropped'), r.selected ? 'success' : 'outline') : ''],
    }));
    return `<div class="coef-table">${Table({ columns: [{ label: t('col.variable') }, { label: t('col.coef'), numeric: true, strong: true }, { label: t('col.stdEffect'), numeric: true }, { label: t('col.status') }], rows })}</div>`;
  }
  const grouped = model.family === 'multinomial';
  const hasRatio = Boolean(model.ratioLabel);
  const hasEffect = model.rows.some((r) => r.effect !== undefined);
  const columns = [
    ...(grouped ? [{ label: t('col.group') }] : []),
    { label: t('col.variable') }, { label: t('col.coef'), numeric: true, strong: true }, { label: t('col.se'), numeric: true },
    { label: usesTStatistic(model.method) ? 't' : 'z', numeric: true }, { label: 'p', numeric: true }, { label: t('col.ci'), numeric: true },
    ...(hasRatio ? [{ label: model.ratioLabel, numeric: true }] : []),
    ...(hasEffect ? [{ label: t('col.ame'), numeric: true }] : []),
  ];
  const rows = model.rows.map((r) => ({
    cells: [
      ...(grouped ? [bdi(r.group)] : []),
      bdi(r.name), fmt(r.b), fmt(r.se), fmt(r.stat, 3), `${fmtP(r.p)} ${stars(r.p)}`, `${fmt(r.lo, 3)} … ${fmt(r.hi, 3)}`,
      ...(hasRatio ? [r.meta || grouped ? fmt(r.ratio, 3) : ''] : []),
      ...(hasEffect ? [r.effect !== undefined ? fmt(r.effect, 3) : ''] : []),
    ],
  }));
  const footnote = `<p class="muted small">*** p&lt;0.001 · ** p&lt;0.01 · * p&lt;0.05 · ${seDescription(model)}${hasEffect ? ` · ${t('note.ame')}` : ''}</p>`;
  return `<div class="coef-table">${Table({ columns, rows })}</div>` + footnote;
}

// ---------- interpretation ----------

function sizeText(model, row) {
  return model.log ? fmtPercent(fmt(Math.abs(Math.exp(row.b) - 1) * 100, 3)) : `${fmt(Math.abs(row.b), 3)} ${t('word.units')}`;
}

/** Linear probability model: coefficients are changes in probability, read as percentage points. */
function interpretLpm(row, model) {
  const { meta } = row, points = fmt(Math.abs(row.b) * 100, 3), level = bdi(model.y.levels[1]), y = bdi(model.y.name);
  if (meta.kind === 'term') return t('int.term', { name: bdi(row.name), dir: t(row.b > 0 ? 'dir.positive' : 'dir.negative') });
  if (meta.kind === 'dummy') return t('int.lpm.dummy', { ref: bdi(meta.reference), group: bdi(meta.level), y, level, points, dir: t(row.b > 0 ? 'word.higher' : 'word.lower') });
  return t('int.lpm.numeric', { x: bdi(meta.source.name), y, level, points, dir: t(row.b > 0 ? 'word.increases' : 'word.decreases') });
}

function interpretLinear(row, model) {
  if (model.lpm) return interpretLpm(row, model);
  const y = bdi(model.y.name), { meta } = row, size = sizeText(model, row), up = row.b > 0;
  if (meta.kind === 'dummy') return t('int.dummy', { ref: bdi(meta.reference), level: bdi(meta.level), y, size, dir: t(up ? 'word.more' : 'word.less') });
  if (meta.kind === 'term') return t('int.term', { name: bdi(row.name), dir: t(up ? 'dir.positive' : 'dir.negative') });
  return t('int.numeric', { x: bdi(meta.source.name), y, size, dir: t(up ? 'word.increase' : 'word.decrease') });
}

function interpretRatio(row, model, key) {
  const { meta } = row;
  const change = `${fmtPercent(fmt(Math.abs(row.ratio - 1) * 100, 3))} ${t(row.ratio > 1 ? 'word.higher' : 'word.lower')}`;
  const params = { y: bdi(model.y.name), level: bdi(meta.level ?? ''), ref: bdi(meta.reference ?? ''), x: bdi(meta.source.name), change, ratio: fmt(row.ratio, 3), outcomeLevel: bdi(model.y.levels?.[1] ?? ''), group: bdi(row.group ?? ''), base: bdi(model.reference ?? '') };
  if (meta.kind === 'term') return t('int.term', { name: bdi(row.name), dir: t(row.b > 0 ? 'dir.positive' : 'dir.negative') });
  return t(`${key}.${meta.kind === 'dummy' ? 'dummy' : 'numeric'}`, params);
}

export function interpretRow(row, model) {
  switch (model.method) {
    case 'logit': return interpretRatio(row, model, 'int.logit');
    case 'probit': return row.meta.kind === 'term'
      ? t('int.term', { name: bdi(row.name), dir: t(row.b > 0 ? 'dir.positive' : 'dir.negative') })
      : t('int.probit', { x: bdi(row.meta.source.name), y: bdi(model.y.name), level: bdi(model.y.levels[1]), points: fmt(Math.abs(row.effect) * 100, 3), dir: t(row.effect > 0 ? 'word.increases' : 'word.decreases') });
    case 'poisson': case 'negbin': return interpretRatio(row, model, 'int.count');
    case 'ologit': return interpretRatio(row, model, 'int.ordinal');
    case 'mlogit': return interpretRatio(row, model, 'int.mlogit');
    default: return interpretLinear(row, model);
  }
}

/** Interpretation bullets (HTML). */
export function interpretation(model) {
  const predictors = model.rows.filter((r) => r.meta);
  if (model.family === 'penalized') {
    const kept = predictors.filter((r) => r.selected).sort((a, b) => Math.abs(b.sb) - Math.abs(a.sb));
    const dropped = predictors.filter((r) => !r.selected);
    return `<ul class="bullets">${each(kept, (r) => `<li>${t('int.kept', { x: bdi(r.name), dir: t(r.b > 0 ? 'dir.positive' : 'dir.negative') })}</li>`) || `<li>${t('int.noneKept')}</li>`}</ul>`
      + (dropped.length ? `<p class="muted small">${t('int.droppedList', { list: dropped.map((r) => bdi(r.name)).join(', ') })}</p>` : '');
  }
  const significant = predictors.filter((r) => r.p < 0.05).sort((a, b) => Math.abs(b.sb) - Math.abs(a.sb));
  const rest = predictors.filter((r) => r.p >= 0.05);
  const items = each(significant, (r) => `<li>${interpretRow(r, model)}</li>`) || `<li>${t('int.noneSignificant')}</li>`;
  const note = rest.length ? `<p class="muted small">${t('int.notSignificantList', { list: [...new Set(rest.map((r) => r.name))].map(bdi).join(', ') })}</p>` : '';
  return `<ul class="bullets">${items}</ul>${note}`;
}

// ---------- assumption checks ----------

export function assumptionChecks(model) {
  if (!model.checks?.length) return '';
  return `<ul class="checks">${each(model.checks, (c) => `<li class="check check-${c.status}"><span class="check-icon" aria-hidden="true">${c.status === 'pass' ? '✓' : '!'}</span><span>${t(`check.${c.id}.${c.status}`, { value: fmt(c.value, 3) })}</span></li>`)}</ul>`;
}

// ---------- comparison ----------

/** Compact snapshot of a model for the side-by-side comparison table. */
export function snapshotOf(model, label) {
  const { r2, pseudo, aic, bic } = model.fit;
  return {
    label, method: model.method, outcome: model.y.name, n: model.n, seType: model.seType, cluster: model.cluster,
    fit: { r2, pseudo, aic, bic },
    // `key` is shown in the app; `exportKey` uses the English convention (_cons) for exported tables
    rows: model.rows.map((r) => {
      const name = r.meta ? r.name : '_cons';
      return { key: r.group ? `${r.group}: ${r.name}` : r.name, exportKey: r.group ? `${r.group}: ${name}` : name, b: r.b, se: r.se, p: r.p };
    }),
  };
}

/** esttab-style table: coefficients with stars and standard errors in parentheses, one column per saved model. */
export function comparisonTable(models) {
  const keys = [];
  models.forEach((m) => m.rows.forEach((r) => { if (!keys.includes(r.key)) keys.push(r.key); }));
  const cell = (m, key) => {
    const r = m.rows.find((x) => x.key === key);
    if (!r) return '<span class="muted">—</span>';
    const se = Number.isFinite(r.se) ? `<br><span class="muted small">(${fmt(r.se, 3)})</span>` : '';
    return `${fmt(r.b, 3)}${stars(r.p)}${se}`;
  };
  const footRow = (label, value) => `<tr class="table-foot"><td>${label}</td>${each(models, (m) => `<td class="num-col">${value(m)}</td>`)}</tr>`;
  const head = each(models, (m) => `<th class="num-col"><div>${esc(m.label)}</div><div class="muted small">${esc(methodLabel(m.method))}</div><button type="button" class="btn btn-link btn-sm" data-action="remove-model" data-label="${esc(m.label)}">${t('cmp.remove')}</button></th>`);
  const body = each(keys, (key) => `<tr><td>${bdi(key)}</td>${each(models, (m) => `<td class="num-col">${cell(m, key)}</td>`)}</tr>`);
  const footer = footRow(t('cmp.outcome'), (m) => bdi(m.outcome))
    + footRow('N', (m) => m.n)
    + footRow(t('cmp.fit'), (m) => (m.fit.r2 !== undefined ? `R² = ${fmt(m.fit.r2, 3)}` : m.fit.pseudo !== undefined ? `${t('stat.pseudoR2')} = ${fmt(m.fit.pseudo, 3)}` : '—'))
    + footRow('AIC', (m) => fmt(m.fit.aic, 6))
    + footRow('BIC', (m) => fmt(m.fit.bic, 6))
    + footRow(t('cmp.se'), (m) => esc(seDescription(m)));
  return `<div class="table-wrap"><table class="table"><thead><tr><th>${t('col.variable')}</th>${head}</tr></thead><tbody>${body}${footer}</tbody></table></div><p class="muted small">${t('cmp.note')}</p>`;
}
