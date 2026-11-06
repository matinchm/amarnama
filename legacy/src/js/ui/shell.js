/**
 * Application shell, laid out like a macOS window:
 * a translucent toolbar, a Variables sidebar, the content area with a segmented tab control,
 * and a status bar. Static markup lives in the host page; this module fills in the dynamic parts.
 */
import { LANGUAGES, getLanguage, t } from '../i18n/index.js';
import { esc } from '../lib/html.js';
import { methodLabel } from '../stats/methods.js';
import { state } from '../state.js';
import { TAB_IDS, tabLabel } from './labels.js';
import { renderToolWindow } from './tool-window.js';

const ICON_VARIABLES = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M4 6h16M4 12h16M4 18h10" stroke="currentColor" stroke-width="2" stroke-linecap="round" fill="none"/></svg>';
const ICON_LOGO = '<svg viewBox="0 0 32 32" width="24" height="24" aria-hidden="true"><rect x="1" y="1" width="30" height="30" rx="7.5" fill="hsl(var(--primary))"/><path d="M9 22V17M14 22V11M19 22V15M24 22V9" stroke="hsl(var(--primary-foreground))" stroke-width="2.6" stroke-linecap="round" fill="none"/></svg>';

/** Host markup: ids are referenced by app.js. */
export const SHELL = `
<div class="ide" id="ide">
  <header class="titlebar" id="titlebar"></header>
  <div class="workspace">
    <aside class="island tool-window" id="tool-window"></aside>
    <main class="island editor">
      <div class="editor-tabs"><div class="editor-tabs-inner" id="tabs" role="tablist"></div></div>
      <div class="editor-content" id="page"></div>
    </main>
  </div>
  <footer class="statusbar" id="statusbar"></footer>
</div>`;

function renderTitlebar() {
  const ds = state.dataset;
  const languages = LANGUAGES.map((l) => `<button type="button" class="segment" aria-pressed="${getLanguage() === l.id}" data-action="set-language" data-id="${l.id}">${l.label}</button>`).join('');
  const sheetPicker = state.workbook && state.workbook.SheetNames.length > 1
    ? `<select id="sheet-select" class="select select-sm" data-action="select-sheet" aria-label="${t('app.sheet')}">${state.workbook.SheetNames.map((s) => `<option ${s === state.sheet ? 'selected' : ''}>${esc(s)}</option>`).join('')}</select>` : '';
  return `<button type="button" class="icon-btn sidebar-toggle" data-action="toggle-tool-window" aria-pressed="${state.toolWindow.open}" title="${t('tw.title')}" aria-label="${t('tw.title')}">${ICON_VARIABLES}</button>
    <div class="brand">${ICON_LOGO}<span>${t('app.name')}</span></div>
    <div class="crumb">${ds ? `<span class="crumb-file" title="${esc(ds.name)}">${esc(ds.name)}</span>` : ''}${sheetPicker}</div>
    <div class="titlebar-actions">
      <label class="btn btn-default btn-sm" for="file-input">${t('app.openFile')}</label>
      <div class="segmented" role="group" aria-label="${t('app.language')}">${languages}</div>
    </div>`;
}

function renderStatusbar() {
  const ds = state.dataset;
  const model = state.lastModel && !state.lastModel.error ? ` · ${methodLabel(state.lastModel.method)} (N = ${state.lastModel.n})` : '';
  const left = ds ? `${t('status.dataset', { rows: ds.rowCount.toLocaleString('en-US'), columns: ds.columns.length })}${model}` : t('status.empty');
  return `<span>${left}</span><span class="muted">${t('status.privacy')}</span>`;
}

/** Redraw title bar, stripe, tabs, tool window and status bar (not the page itself). */
export function renderChrome() {
  document.getElementById('titlebar').innerHTML = renderTitlebar();
  document.getElementById('tabs').innerHTML = TAB_IDS.map((id) =>
    `<button type="button" class="editor-tab" role="tab" aria-selected="${state.tab === id}" data-action="tab" data-id="${id}">${tabLabel(id)}</button>`).join('');
  document.getElementById('statusbar').innerHTML = renderStatusbar();
  applyToolWindow();
}

/** Show/hide, dock/float and fill the Variables tool window. */
export function applyToolWindow() {
  const el = document.getElementById('tool-window');
  const { open, floating, rect } = state.toolWindow;
  el.hidden = !open || !state.dataset;
  el.classList.toggle('is-floating', floating);
  if (floating) Object.assign(el.style, { left: `${rect.left}px`, top: `${rect.top}px`, width: `${rect.width}px`, height: `${rect.height}px` });
  else ['left', 'top', 'width', 'height'].forEach((p) => { el.style[p] = ''; });
  if (!el.hidden) el.innerHTML = renderToolWindow();
}
