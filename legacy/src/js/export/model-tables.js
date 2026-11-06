/**
 * Table specs (see tables.js) for regression output: the coefficient table of one model and the
 * esttab-style comparison of saved models. Exports use English labels, the convention for papers.
 */
import { translate } from '../i18n/index.js';
import { fmt, fmtP, stars } from '../lib/format.js';
import { usesTStatistic } from '../stats/methods.js';
import { cell } from './tables.js';

const STAR_NOTE = '*** p<0.001, ** p<0.01, * p<0.05';
const SE_SHORT = { classic: 'conventional', robust: 'robust', cluster: 'clustered', bootstrap: 'bootstrap', none: 'none' };
const methodName = (method) => translate('en', `method.${method}`);
const rowName = (r) => (r.meta ? r.name : '_cons');

/** Standard-error description for table notes. */
export function seNote(seType, cluster) {
  if (seType === 'cluster') return cluster ? `Standard errors clustered by ${cluster.name} (${cluster.count} clusters)` : 'Standard errors clustered by entity';
  if (seType === 'robust') return 'Robust (sandwich) standard errors';
  if (seType === 'bootstrap') return 'Bootstrap standard errors';
  if (seType === 'none') return 'No standard errors (penalized estimator)';
  return 'Conventional standard errors';
}

/** N plus the main fit measures, on one line. */
function fitNote(model) {
  const f = model.fit;
  const parts = [`N = ${model.n}`];
  if (model.method === 'fe') parts.push(`Within R2 = ${fmt(f.r2, 3)}`, `Entities = ${f.groups}`);
  else if (f.r2 !== undefined) parts.push(`R2 = ${fmt(f.r2, 3)}`);
  if (f.adj !== undefined) parts.push(`Adj. R2 = ${fmt(f.adj, 3)}`);
  if (f.pseudo !== undefined) parts.push(`Pseudo R2 = ${fmt(f.pseudo, 3)}`);
  if (f.F !== undefined) parts.push(`F(${f.df1}, ${f.df2}) = ${fmt(f.F, 4)}`);
  if (f.lr !== undefined) parts.push(`LR chi2(${f.df1}) = ${fmt(f.lr, 4)}`);
  if (f.aic !== undefined) parts.push(`AIC = ${fmt(f.aic, 6)}`, `BIC = ${fmt(f.bic, 6)}`);
  if (model.method === 'quantile') parts.push(`tau = ${f.tau}`);
  if (f.auc !== undefined) parts.push(`AUC = ${fmt(f.auc, 3)}`);
  if (f.firstStageF !== undefined) parts.push(`First-stage F = ${fmt(f.firstStageF, 4)}`);
  return parts.join(', ');
}

/** Coefficient table of one model. */
export function coefficientSpec(model) {
  const title = `${methodName(model.method)}. Dependent variable: ${model.y.name}${model.log ? ' (log)' : ''}`;
  if (model.family === 'penalized') {
    return {
      title, sheetName: 'Coefficients',
      columns: [{ label: 'Variable', align: 'left' }, { label: 'Coef.' }, { label: 'Std. effect' }, { label: 'Status', align: 'left' }],
      rows: model.rows.map((r) => [cell(rowName(r)), cell(fmt(r.b, 4), r.b), cell(r.meta ? fmt(r.sb, 3) : '', r.meta ? r.sb : ''), cell(r.meta ? (r.selected ? 'kept' : 'dropped') : '')]),
      notes: [fitNote(model), `lambda = ${fmt(model.fit.lambda, 4)} (5-fold cross-validation)`],
    };
  }
  const grouped = model.family === 'multinomial';
  const stat = usesTStatistic(model.method) ? 't' : 'z';
  const ratio = model.ratioLabel;
  const hasEffect = model.rows.some((r) => r.effect !== undefined);
  const columns = [
    ...(grouped ? [{ label: 'Outcome', align: 'left' }] : []),
    { label: 'Variable', align: 'left' }, { label: 'Coef.' }, { label: 'Std. Err.' }, { label: stat }, { label: `P>|${stat}|` },
    { label: '95% CI low' }, { label: '95% CI high' },
    ...(ratio ? [{ label: ratio }] : []),
    ...(hasEffect ? [{ label: 'AME' }] : []),
    { label: 'Sig.', align: 'left', machineOnly: true },
  ];
  const rows = model.rows.map((r) => [
    ...(grouped ? [cell(r.group)] : []),
    cell(rowName(r)), cell(`${fmt(r.b, 4)}${stars(r.p)}`, r.b), cell(fmt(r.se, 4), r.se), cell(fmt(r.stat, 3), r.stat),
    cell(fmtP(r.p), r.p), cell(fmt(r.lo, 4), r.lo), cell(fmt(r.hi, 4), r.hi),
    ...(ratio ? [r.ratio !== undefined && (r.meta || grouped) ? cell(fmt(r.ratio, 4), r.ratio) : cell('')] : []),
    ...(hasEffect ? [r.effect !== undefined ? cell(fmt(r.effect, 4), r.effect) : cell('')] : []),
    cell(stars(r.p)),
  ]);
  const notes = [fitNote(model), seNote(model.seType, model.cluster), STAR_NOTE];
  if (grouped) notes.push(`Base outcome: ${model.reference}`);
  if (hasEffect) notes.push('AME: average marginal effect on the probability');
  return { title, sheetName: 'Coefficients', columns, rows, notes };
}

/** Comparison of saved models: coefficient with stars, standard error in parentheses below (esttab style). */
export function comparisonSpec(models) {
  const keys = [];
  models.forEach((m) => m.rows.forEach((r) => { if (!keys.includes(r.exportKey)) keys.push(r.exportKey); }));
  const columns = [{ label: '', align: 'left' }, ...models.map((m) => ({ label: `(${m.label})` }))];
  const rows = [];
  for (const key of keys) {
    const found = models.map((m) => m.rows.find((r) => r.exportKey === key));
    rows.push([cell(key), ...found.map((r) => (r ? cell(`${fmt(r.b, 4)}${stars(r.p)}`, r.b) : cell('')))]);
    rows.push([cell(''), ...found.map((r) => (r && Number.isFinite(r.se) ? cell(`(${fmt(r.se, 4)})`, r.se) : cell('')))]);
  }
  const footer = (label, pick) => rows.push([cell(label), ...models.map((m) => pick(m))]);
  footer('Dependent variable', (m) => cell(m.outcome));
  footer('Method', (m) => cell(methodName(m.method)));
  footer('N', (m) => cell(String(m.n), m.n));
  footer('R2 / Pseudo R2', (m) => cell(fmt(m.fit.r2 ?? m.fit.pseudo, 3), m.fit.r2 ?? m.fit.pseudo));
  footer('AIC', (m) => (m.fit.aic !== undefined ? cell(fmt(m.fit.aic, 6), m.fit.aic) : cell('')));
  footer('BIC', (m) => (m.fit.bic !== undefined ? cell(fmt(m.fit.bic, 6), m.fit.bic) : cell('')));
  footer('Std. errors', (m) => cell(SE_SHORT[m.seType]));
  return { title: 'Model comparison', sheetName: 'Comparison', columns, rows, notes: ['Standard errors in parentheses', STAR_NOTE] };
}

/** Joint significance tests of categorical variables. */
export function jointTestsSpec(model) {
  return {
    title: 'Joint significance of categorical variables', sheetName: 'Joint tests',
    columns: [{ label: 'Variable', align: 'left' }, { label: 'Test', align: 'left' }, { label: 'df' }, { label: 'Statistic' }, { label: 'p' }],
    rows: model.jointTests.map((j) => [cell(j.name), cell(j.test), cell(String(j.q), j.q), cell(fmt(j.stat, 4), j.stat), cell(fmtP(j.p), j.p)]),
    notes: ['H0: all levels of the variable have zero effect'],
  };
}
