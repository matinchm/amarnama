/** Relationship between two variables. The right test is chosen automatically from their types. */
import { getRelations, describeRelation } from '../../analysis/insights.js';
import { boxPlot } from '../../charts/distribution.js';
import { scatterPlot, stackedBars } from '../../charts/relation.js';
import { fmt, fmtP } from '../../lib/format.js';
import { bdi, each, esc, num } from '../../lib/html.js';
import { analyzePair, spearman, strengthWord } from '../../stats/pair.js';
import { t } from '../../i18n/index.js';
import { tCritical } from '../../stats/distributions.js';
import { columnNamed, state, usableColumns } from '../../state.js';
import { Alert, Badge, Button, Card, Disclosure, EmptyState, Select, Stat, Table } from '../components.js';
import { typeLabel } from '../labels.js';

const significance = (p) => (p < 0.05 ? Badge(t('word.significantPlain'), 'success') : Badge(t('word.notSignificantPlain'), 'secondary'));
const bold = (text) => `<b>${text}</b>`;

function correlationView(r, a, b) {
  const direction = t(r.r > 0 ? 'dir.positive' : 'dir.negative');
  const verdict = r.p < 0.05
    ? t('pair.corrVerdict', { strength: strengthWord(r.strength), direction, a: bdi(a.name), b: bdi(b.name), trend: t(r.r > 0 ? 'word.tendsUp' : 'word.tendsDown') })
    : t('pair.corrNone');
  return {
    stats: [
      Stat({ label: t('pair.corr'), value: fmt(r.r, 3), hint: `${strengthWord(r.strength)} · ${direction}` }),
      Stat({ label: 'p-value', value: fmtP(r.p), hint: significance(r.p) }),
      Stat({ label: t('pair.pairs'), value: r.n }),
    ],
    verdict, tone: r.p < 0.05 ? 'success' : 'default',
    chart: scatterPlot(r.xs, r.ys, { xLabel: a.name, yLabel: b.name, fit: { slope: r.slope, intercept: r.intercept } }),
    details: `<p class="muted small">${t('pair.fitLine', { y: bdi(b.name), intercept: num(r.intercept), slope: num(r.slope), x: bdi(a.name), rho: num(spearman(r), 3) })}</p>`,
    model: { y: b.name, x: a.name },
  };
}

function groupView(r) {
  const two = r.test === 't';
  const verdict = r.p < 0.05
    ? t('pair.groupVerdict', { num: bdi(r.num.name), cat: bdi(r.cat.name), bold: bold(t('word.significantDifference')) }) + (two ? ' ' + t('pair.diff', { diff: num(r.diff), lo: num(r.diffLo), hi: num(r.diffHi) }) : '')
    : t('pair.groupNone');
  const rows = r.groups.map((g) => {
    const crit = tCritical(g.n - 1);
    return { cells: [bdi(g.level), g.n, fmt(g.mean), fmt(g.sd), `${fmt(g.mean - crit * g.se, 3)} – ${fmt(g.mean + crit * g.se, 3)}`] };
  });
  return {
    stats: [
      Stat({ label: two ? t('pair.tStat') : t('pair.fStat'), value: fmt(r.stat, 3), hint: two ? t('pair.welch') : 'ANOVA' }),
      Stat({ label: 'p-value', value: fmtP(r.p), hint: significance(r.p) }),
      Stat({ label: two ? t('pair.effectD') : t('pair.effectEta'), value: fmt(two ? r.d : r.eta2, 3) }),
    ],
    verdict, tone: r.p < 0.05 ? 'success' : 'default',
    chart: `${boxPlot(r.groups, r.num.name)}<p class="muted small">${t('pair.boxHelp')}</p>`,
    details: Table({
      columns: [{ label: t('col.group') }, { label: 'n', numeric: true }, { label: t('col.mean'), numeric: true }, { label: t('col.sd'), numeric: true }, { label: t('col.ci'), numeric: true }],
      rows,
    }),
    model: { y: r.num.name, x: r.cat.name },
  };
}

function chiView(r, a, b) {
  const verdict = r.p < 0.05
    ? t('pair.chiVerdict', { a: bdi(a.name), b: bdi(b.name), bold: bold(t('word.significantAssociation')), strength: strengthWord(r.V) })
    : t('pair.chiNone');
  const rows = r.rowLevels.map((level, i) => ({ cells: [bdi(level), ...r.cIdx.map((j) => r.observed[r.rIdx[i]][j])] }));
  const warn = r.smallFraction > 0.2 ? Alert({ tone: 'warning', body: t('pair.smallCells') }) : '';
  return {
    stats: [
      Stat({ label: 'χ²', value: fmt(r.chi, 3), hint: `df = ${r.df}` }),
      Stat({ label: 'p-value', value: fmtP(r.p), hint: significance(r.p) }),
      Stat({ label: t('pair.cramer'), value: fmt(r.V, 3), hint: strengthWord(r.V) }),
    ],
    verdict, tone: r.p < 0.05 ? 'success' : 'default',
    chart: stackedBars(r),
    details: warn + Table({ columns: [{ label: `${bdi(a.name)} \\ ${bdi(b.name)}` }, ...r.colLevels.map((c) => ({ label: bdi(c), numeric: true }))], rows }),
    model: null,
  };
}

function resultView(result, a, b) {
  if (result.kind === 'corr') return correlationView(result, a, b);
  if (result.kind === 'group') return groupView(result);
  return chiView(result, a, b);
}

function renderResult(a, b) {
  const result = analyzePair(a, b);
  if (result.kind === 'none') return Alert({ tone: 'warning', body: result.reason });
  const view = resultView(result, a, b);
  const modelButton = view.model
    ? Button({ label: t('pair.buildModel'), variant: 'outline', action: 'model-from-pair', data: view.model })
    : '';
  return `<div class="grid grid-stats">${view.stats.join('')}</div>
    ${Alert({ tone: view.tone, body: view.verdict })}
    ${Card({ body: view.chart })}
    ${Disclosure(t('pair.details'), view.details)}
    <div>${modelButton}</div>`;
}

function relationList() {
  const relations = getRelations(state.dataset).slice(0, 6);
  if (!relations.length) return EmptyState(t('pair.noRelations'));
  return `<div class="stack">${each(relations, (rel) => `<button type="button" class="list-row" data-action="open-pair" data-a="${esc(rel.a.name)}" data-b="${esc(rel.b.name)}">${describeRelation(rel)}</button>`)}</div>`;
}

export function renderPair() {
  const usable = usableColumns();
  if (usable.length < 2) return EmptyState(t('pair.needTwo'));

  const a = columnNamed(state.pair.a) ?? usable[0];
  const b = columnNamed(state.pair.b) ?? usable.find((c) => c !== a);
  state.pair = { a: a.name, b: b.name };

  const options = usable.map((c) => ({ value: c.name, label: `${c.name} · ${typeLabel(c.type)}` }));
  const picker = `<div class="toolbar">
    ${Select({ id: 'pair-a', value: a.name, options, action: 'pair-a', label: t('pair.first') })}
    ${Button({ label: '⇄', variant: 'outline', action: 'pair-swap' })}
    ${Select({ id: 'pair-b', value: b.name, options, action: 'pair-b', label: t('pair.second') })}</div>`;

  return `${Card({ body: picker })}
    ${a === b ? EmptyState(t('pair.pickDifferent')) : renderResult(a, b)}
    ${Card({ title: t('pair.standout'), description: t('pair.standoutHelp'), body: relationList() })}`;
}
