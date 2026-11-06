/**
 * Standalone HTML report of a fitted model (opens in any browser and in Word).
 * Prose follows the UI language; tables use the English export specs.
 */
import { getDirection, getLanguage, t } from '../i18n/index.js';
import { esc } from '../lib/html.js';
import { methodLabel } from '../stats/methods.js';
import { assumptionChecks, interpretation, modelSummary, seDescription } from '../ui/model-report.js';
import { coefficientSpec, comparisonSpec, jointTestsSpec } from './model-tables.js';
import { htmlTable } from './tables.js';

const REPORT_CSS = `
  body { font: 15px/1.6 -apple-system, BlinkMacSystemFont, 'Segoe UI', Vazirmatn, Tahoma, sans-serif; color: #1d1d1f; max-width: 920px; margin: 40px auto; padding: 0 24px; }
  h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 32px 0 10px; }
  .meta { color: #6e6e73; font-size: 13px; }
  .summary { background: #f0f6ff; border-radius: 12px; padding: 12px 16px; }
  table { border-collapse: collapse; width: 100%; font: 13px/1.4 ui-monospace, 'SF Mono', Menlo, Consolas, monospace; direction: ltr; margin-top: 8px; }
  caption { text-align: left; font-weight: 600; padding-bottom: 6px; font-family: inherit; }
  th, td { padding: 6px 10px; border-bottom: 1px solid #e5e5ea; } th { border-bottom: 2px solid #1d1d1f; }
  .left { text-align: left; } .right { text-align: right; }
  .notes { color: #6e6e73; font-size: 12px; direction: ltr; text-align: left; }
  ul { padding-inline-start: 20px; } .checks { list-style: none; padding: 0; } .check-icon { display: inline-block; width: 1.4em; font-weight: 700; }
  .check-pass .check-icon { color: #248a3d; } .check-warn .check-icon { color: #c93400; }
  footer { margin-top: 40px; color: #8e8e93; font-size: 12px; }`;

/** @returns a complete HTML document as a string */
export function reportDocument({ model, datasetName, savedModels = [] }) {
  const section = (title, body) => (body ? `<h2>${title}</h2>${body}` : '');
  const warnings = model.warnings.length ? `<ul>${model.warnings.map((w) => `<li>${w}</li>`).join('')}</ul>` : '';
  const date = new Date().toLocaleString(getLanguage() === 'fa' ? 'fa-IR' : 'en-US');
  return `<!doctype html>
<html lang="${getLanguage()}" dir="${getDirection()}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(t('report.title'))}: ${esc(model.y.name)}</title><style>${REPORT_CSS}</style></head><body>
<h1>${esc(t('report.title'))}</h1>
<p class="meta">${t('report.meta', { dataset: esc(datasetName), method: esc(methodLabel(model.method)), y: esc(model.y.name), n: model.n, se: esc(seDescription(model)) })}</p>
<p class="summary">${modelSummary(model)}</p>
${section(t('reg.interpretation'), interpretation(model))}
${section(t('coef.title'), htmlTable(coefficientSpec(model)))}
${section(t('joint.title'), model.jointTests?.length ? htmlTable(jointTestsSpec(model)) : '')}
${section(t('reg.assumptions'), assumptionChecks(model))}
${section(t('take.watch'), warnings)}
${section(t('cmp.title'), savedModels.length ? htmlTable(comparisonSpec(savedModels)) : '')}
<footer>${t('report.generated', { date: esc(date) })}</footer>
</body></html>`;
}
