/**
 * Export panel shared by the coefficient table and the model comparison:
 * pick a format, preview it, then download the file or copy the text.
 */
import { EXPORT_FORMATS, fileExtension, renderTable } from '../export/tables.js';
import { t } from '../i18n/index.js';
import { canDownload } from '../lib/download.js';
import { esc } from '../lib/html.js';
import { state } from '../state.js';
import { Button } from './components.js';

/**
 * @param {object} spec    table spec (export/tables.js)
 * @param {'model'|'comparison'} target  which table is exported (passed back to the actions)
 */
export function exportPanel(spec, target) {
  const format = state.exportFormat;
  const formats = EXPORT_FORMATS.map((f) => `<button type="button" class="segment" aria-pressed="${format === f}" data-action="set-export-format" data-format="${f}">${t(`exp.fmt.${f}`)}</button>`).join('');
  const download = canDownload(fileExtension(format))
    ? Button({ label: t('exp.download', { ext: `.${fileExtension(format)}` }), action: 'download-export', data: { target } })
    : '';
  const copyNote = format === 'xlsx' ? `<p class="muted small">${t('exp.xlsxCopyNote')}</p>` : '';
  return `<div class="export-panel">
    <div class="export-head"><div><h4 class="take-title">${t('exp.title')}</h4><p class="muted small">${t('exp.help')}</p></div>
      <div class="segmented" role="group" aria-label="${t('exp.title')}">${formats}</div></div>
    <textarea class="export-box" readonly dir="ltr" rows="10" aria-label="${t('exp.title')}">${esc(renderTable(spec, format))}</textarea>
    ${copyNote}
    <div class="row">${download}${Button({ label: t('exp.copy'), variant: download ? 'secondary' : 'default', action: 'copy-export', data: { target } })}${Button({ label: t('exp.close'), variant: 'ghost', action: 'toggle-export', data: { target } })}</div>
    ${download ? '' : `<p class="muted small">${t('exp.noDownload')}</p>`}</div>`;
}
