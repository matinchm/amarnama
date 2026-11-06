/**
 * Application entry: boots the shell, loads data, routes tabs and wires every `data-action`.
 * Pages are pure functions of `state`; handlers below change state and call `render()`.
 */
import { getQualityNotes, getRelations, getSuggestions, rankPredictors } from './analysis/insights.js';
import { buildDataset, replaceColumn } from './data/dataset.js';
import { buildColumn } from './data/columns.js';
import { readWorkbook, sheetRows } from './data/files.js';
import { sampleRows } from './data/sample.js';
import { getDirection, getLanguage, restoreLanguage, setLanguage, t } from './i18n/index.js';
import { esc } from './lib/html.js';
import { clearPairCache } from './stats/pair.js';
import { columnNamed, resetRegression, state, usableColumns } from './state.js';
import { setModelReadyHandler } from './ui/model-cache.js';
import { renderData, dataTable } from './ui/pages/data.js';
import { renderOverview } from './ui/pages/overview.js';
import { renderPair } from './ui/pages/pair.js';
import { renderRegression, requestRun } from './ui/pages/regression.js';
import { coefficientSpec, comparisonSpec } from './export/model-tables.js';
import { datasetWorkbook } from './export/data-file.js';
import { descriptiveSpec } from './export/descriptives.js';
import { reportDocument } from './export/report.js';
import { renderTable, tableFile } from './export/tables.js';
import { initDownloads, safeFileName, saveFile } from './lib/download.js';
import { snapshotOf } from './ui/model-report.js';
import { TAB_IDS } from './ui/labels.js';
import { SHELL, renderChrome } from './ui/shell.js';

const PAGES = { overview: renderOverview, pair: renderPair, regression: renderRegression, data: renderData };
const $ = (selector) => document.querySelector(selector);

// ---------- rendering ----------

function renderPage({ keepScroll = true } = {}) {
  const page = $('#page');
  // remember the scroll position of the page and of any inner scroll area (e.g. regression settings / results)
  const panes = keepScroll ? Object.fromEntries([...page.querySelectorAll('[data-scroll-key]')].map((el) => [el.dataset.scrollKey, el.scrollTop])) : {};
  const scroll = keepScroll ? page.scrollTop : 0;
  page.innerHTML = state.dataset ? safely(PAGES[state.tab]) : `<div class="empty">${t('app.noData')}</div>`;
  page.scrollTop = scroll;
  page.querySelectorAll('[data-scroll-key]').forEach((el) => { el.scrollTop = panes[el.dataset.scrollKey] ?? 0; });
  if (state.tab === 'data' && state.dataset) bindDataSearch();
}

/** A failing page must not take the whole app down: show the error instead. */
function safely(renderFn) {
  try {
    return renderFn();
  } catch (error) {
    console.error(error);
    return `<div class="alert alert-destructive"><div class="alert-body">${t('app.renderError', { message: esc(error.message) })}</div></div>`;
  }
}

function render(options) {
  const root = $('#app');
  root.dir = getDirection();
  root.lang = getLanguage();
  document.documentElement.lang = getLanguage();   // lets CSS pick Vazirmatn for Persian
  renderChrome();
  renderPage(options);
}

function bindDataSearch() {
  const input = $('#data-search');
  input?.addEventListener('input', () => {
    state.search = input.value;
    $('#data-table').innerHTML = dataTable();
  });
}

function toast(message) {
  const el = $('#toast');
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.hidden = true; }, 3800);
}

/** Tabs where the Variables sidebar opens by default; on analysis tabs the results get the full width. */
const SIDEBAR_TABS = new Set(['overview', 'data']);

function setTab(id) {
  if (id !== state.tab && !state.toolWindow.floating) state.toolWindow.open = SIDEBAR_TABS.has(id) && window.innerWidth >= 760;
  state.tab = id;
  try { history.replaceState(null, '', `#${id}`); } catch { /* sandboxed frames may block history */ }
  render({ keepScroll: false });
}

// ---------- busy overlay ----------

/**
 * Wait until the browser has painted, so a just-shown overlay is visible before heavy work blocks the thread.
 * requestAnimationFrame is paused in background tabs, so a timer guarantees we never wait forever.
 */
function nextPaint() {
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => { if (!settled) { settled = true; resolve(); } };
    requestAnimationFrame(() => setTimeout(finish, 0));
    setTimeout(finish, 120);
  });
}

function setBusy(messageKey) {
  const overlay = $('#busy');
  overlay.hidden = !messageKey;
  if (messageKey) $('#busy-text').textContent = t(messageKey);
}

/** Show the overlay while `work` runs (after a paint), always hiding it afterwards. */
async function runBusy(messageKey, work) {
  setBusy(messageKey);
  await nextPaint();
  try { return await work(); } finally { setBusy(null); }
}

// ---------- data loading ----------

function showDataset(dataset) {
  if (!dataset.columns.length || dataset.rowCount < 2) { toast(t('app.emptyFile')); return; }
  clearPairCache();
  state.dataset = dataset;
  state.selectedVariable = (dataset.columns.find((c) => c.type !== 'id') ?? dataset.columns[0]).name;
  const usable = usableColumns();
  state.pair = { a: usable[0]?.name ?? null, b: usable[1]?.name ?? null };
  state.savedModels = [];
  state.modelCounter = 0;
  state.exportTarget = null;
  state.lastModel = null;
  state.search = '';
  resetRegression();
  render({ keepScroll: false });
}

/** Everything the overview shows: quality notes, standout relationships and suggested models. */
function analyzeOverview(dataset) {
  try {
    getQualityNotes(dataset);
    getRelations(dataset);
    getSuggestions(dataset);
  } catch (error) {
    console.error(error);   // the page still renders; the affected card shows what it has
  }
}

/** Build the table, then finish the overview analysis — all behind the overlay, so nothing appears half-done. */
async function openDataset(rows, name, isSample) {
  await runBusy('app.building', async () => {
    const dataset = buildDataset(rows(), name, isSample);
    setBusy('app.analyzing');
    await nextPaint();
    analyzeOverview(dataset);
    showDataset(dataset);
  });
}

/** Replace the dataset (type change, flipped outcome) and redo the overview analysis behind the overlay. */
function updateDataset(next) {
  runBusy('app.analyzing', () => {
    analyzeOverview(next);
    state.dataset = next;
    render();
  });
}

async function loadSample() {
  state.workbook = null;
  await openDataset(() => sampleRows(getLanguage()), t('app.sampleName'), true);
}

async function loadSheet(sheetName) {
  state.sheet = sheetName;
  await openDataset(() => sheetRows(state.workbook, sheetName), state.fileName, false);
}

async function loadFile(file) {
  setBusy('app.reading');
  await nextPaint();
  try {
    state.workbook = await readWorkbook(file);
    state.fileName = file.name;
    await loadSheet(state.workbook.SheetNames[0]);
    toast(t('app.loaded', { name: file.name }));
  } catch (error) {
    console.error(error);
    setBusy(null);
    toast(t('app.readError'));
  }
}

// ---------- regression helpers ----------

function applySuggestion(suggestion) {
  resetRegression();
  state.regression.y = suggestion.y.name;
  state.regression.xs = new Set(suggestion.xs.map((c) => c.name));
}

const toggleIn = (set, name) => (set.has(name) ? set.delete(name) : set.add(name));

function copyToClipboard(text, successMessage = t('app.copied')) {
  const fallback = () => {
    const area = document.createElement('textarea');
    area.value = text;
    document.body.appendChild(area);
    area.select();
    try { document.execCommand('copy'); toast(successMessage); } catch { toast(t('app.copyFailed')); }
    area.remove();
  };
  try { navigator.clipboard.writeText(text).then(() => toast(successMessage), fallback); } catch { fallback(); }
}

/** Table spec for an export target: the current model's coefficients or the saved-model comparison. */
function exportSpec(target) {
  if (target === 'comparison') return state.savedModels.length ? { spec: comparisonSpec(state.savedModels), name: 'model_comparison' } : null;
  if (target === 'descriptives') return { spec: descriptiveSpec(state.dataset), name: safeFileName(`descriptives_${state.dataset.name.replace(/\.\w+$/, '')}`) };
  const model = state.lastModel;
  return model && !model.error ? { spec: coefficientSpec(model), name: safeFileName(`${model.y.name}_${model.method}`) } : null;
}

/** Save a generated file and report the outcome (a declined confirmation is not an error). */
async function offerFile(filename, data, mime) {
  try {
    if (await saveFile(filename, data, mime)) toast(t('exp.saved', { name: filename }));
  } catch (error) {
    console.error(error);
    toast(t('exp.failed'));
  }
}

function downloadExport(target) {
  const exported = exportSpec(target);
  if (!exported) return;
  try {
    const file = tableFile(exported.spec, state.exportFormat, exported.name);
    offerFile(file.filename, file.data, file.mime);
  } catch (error) {
    console.error(error);
    toast(t('exp.failed'));
  }
}

function downloadReport() {
  const model = state.lastModel;
  if (!model || model.error) return;
  const html = reportDocument({ model, datasetName: state.dataset.name, savedModels: state.savedModels });
  offerFile(`${safeFileName(`report_${model.y.name}_${model.method}`)}.html`, html, 'text/html;charset=utf-8');
}

function downloadData() {
  try {
    const filename = `${safeFileName(state.dataset.name.replace(/\.\w+$/, ''))}.xlsx`;
    offerFile(filename, datasetWorkbook(state.dataset), 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet');
  } catch (error) {
    console.error(error);
    toast(t('exp.failed'));
  }
}

function flipBinaryOutcome() {
  const y = columnNamed(state.regression.y);
  y.levels = [y.levels[1], y.levels[0]];
  for (let i = 0; i < y.n; i++) if (Number.isFinite(y.num[i])) y.num[i] = 1 - y.num[i];
  clearPairCache();
  updateDataset({ ...state.dataset });   // new object → memoized insights are recomputed
}

// ---------- actions ----------

/** Each handler receives the element that triggered it (so selects/switches can read value/checked). */
const actions = {
  tab: (el) => setTab(el.dataset.id),
  'set-language': (el) => {
    setLanguage(el.dataset.id);
    if (state.dataset?.isSample) { loadSample(); return; }
    render();
  },
  'select-sheet': (el) => { loadSheet(el.value); },

  'open-pair': (el) => { state.pair = { a: el.dataset.a, b: el.dataset.b }; setTab('pair'); },
  'pair-a': (el) => { state.pair.a = el.value; render(); },
  'pair-b': (el) => { state.pair.b = el.value; render(); },
  'pair-swap': () => { state.pair = { a: state.pair.b, b: state.pair.a }; render(); },
  'model-from-pair': (el) => {
    resetRegression();
    state.regression.y = el.dataset.y;
    state.regression.xs = new Set([el.dataset.x]);
    setTab('regression');
  },

  'run-suggestion': (el) => { applySuggestion(getSuggestions(state.dataset)[Number(el.dataset.index)]); setTab('regression'); },
  'run-model': () => { requestRun(); render(); },
  'choose-outcome': (el) => {
    resetRegression();
    state.regression.y = el.dataset.name;
    const outcome = columnNamed(el.dataset.name);
    state.regression.xs = new Set(rankPredictors(state.dataset, outcome, 6).map((c) => c.name));   // start from the ★ predictors
    render({ keepScroll: false });
  },
  'choose-outcome-again': () => { resetRegression(); render({ keepScroll: false }); },
  'dismiss-workflow': () => { state.workflowDismissed = true; render(); },
  'regression-y': (el) => { state.regression.y = el.value; state.regression.xs.delete(el.value); state.regression.method = null; state.regression.log = false; render(); },
  'regression-method': (el) => { state.regression.method = el.value; render(); },
  'toggle-predictor': (el) => { toggleIn(state.regression.xs, el.dataset.name); render(); },
  'select-informative': () => {
    const outcome = columnNamed(state.regression.y);
    state.regression.xs = new Set(rankPredictors(state.dataset, outcome, 6).map((c) => c.name));
    render();
  },
  'clear-predictors': () => { state.regression.xs = new Set(); render(); },
  'toggle-log': (el) => { state.regression.log = el.checked; render(); },
  'toggle-robust': (el) => { state.regression.robust = el.checked; render(); },
  'enable-robust': () => { state.regression.robust = true; render(); },
  'enable-log': () => { state.regression.log = true; render(); },
  'use-method': (el) => { state.regression.method = el.dataset.method; requestRun(); render(); },
  'set-tau': (el) => { state.regression.tau = Number(el.value); render(); },
  'set-entity': (el) => { state.regression.entity = el.value || null; render(); },
  'set-cluster': (el) => { state.regression.cluster = el.value || null; render(); },
  'toggle-endogenous': (el) => { toggleIn(state.regression.endogenous, el.dataset.name); render(); },
  'toggle-instrument': (el) => { toggleIn(state.regression.instruments, el.dataset.name); render(); },
  'toggle-square': (el) => { toggleIn(state.regression.squares, el.dataset.name); render(); },
  'set-interaction-a': (el) => { state.regression.interaction.a = el.value || null; render(); },
  'set-interaction-b': (el) => { state.regression.interaction.b = el.value || null; render(); },
  'flip-outcome': flipBinaryOutcome,
  'toggle-export': (el) => { state.exportTarget = state.exportTarget === el.dataset.target ? null : el.dataset.target; render(); },
  'set-export-format': (el) => { state.exportFormat = el.dataset.format; render(); },
  'copy-export': (el) => {
    const exported = exportSpec(el.dataset.target);
    if (exported) copyToClipboard(renderTable(exported.spec, state.exportFormat), t('exp.copied'));
  },
  'download-export': (el) => downloadExport(el.dataset.target),
  'download-report': downloadReport,
  'download-data': downloadData,
  'save-model': () => {
    if (!state.lastModel || state.lastModel.error) return;
    state.modelCounter += 1;
    state.savedModels.push(snapshotOf(state.lastModel, t('cmp.label', { n: state.modelCounter })));
    toast(t('cmp.saved'));
    render();
  },
  'remove-model': (el) => {
    state.savedModels = state.savedModels.filter((m) => m.label !== el.dataset.label);
    if (!state.savedModels.length && state.exportTarget === 'comparison') state.exportTarget = null;
    render();
  },

  'column-type': (el) => {
    const name = el.closest('[data-name]').dataset.name;
    const index = state.dataset.columns.findIndex((c) => c.name === name);
    updateDataset(replaceColumn(state.dataset, index, buildColumn(name, state.dataset.columns[index].raw, el.value)));
  },
  'select-variable': (el) => { state.selectedVariable = el.dataset.name; state.toolWindow.open = true; renderChrome(); },
  'toggle-tool-window': () => { state.toolWindow.open = !state.toolWindow.open; renderChrome(); },
  'open-variables': () => { state.toolWindow.open = true; renderChrome(); },
  'close-tool-window': () => { state.toolWindow.open = false; renderChrome(); },
  'float-tool-window': () => { state.toolWindow.floating = !state.toolWindow.floating; renderChrome(); },
};

const FORM_TAGS = new Set(['SELECT', 'INPUT']);

document.addEventListener('click', (event) => {
  const el = event.target.closest('[data-action]');
  if (!el || FORM_TAGS.has(event.target.tagName) || event.target.closest('select')) return;
  actions[el.dataset.action]?.(el);
});

// predictor search: filter chips in place so the input keeps focus while typing
document.addEventListener('input', (event) => {
  const input = event.target.closest('[data-filter-chips]');
  if (!input) return;
  state.regression.search = input.value;
  const query = input.value.trim().toLowerCase();
  document.querySelectorAll(`[data-chips="${input.dataset.filterChips}"] .chip`).forEach((chip) => {
    chip.hidden = Boolean(query) && chip.getAttribute('aria-pressed') !== 'true' && !chip.dataset.name.toLowerCase().includes(query);
  });
});

// Enter estimates the model when the page is waiting for "Estimate model"
document.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || state.tab !== 'regression' || event.target.closest('input, textarea, select, button')) return;
  document.querySelector('[data-action="run-model"]')?.click();
});

document.addEventListener('change', (event) => {
  const el = event.target.closest('[data-action]');
  if (el && FORM_TAGS.has(el.tagName)) actions[el.dataset.action]?.(el);
});

// ---------- floating tool window: drag by its header ----------

document.addEventListener('pointerdown', (event) => {
  const handle = event.target.closest('[data-drag-handle]');
  const win = $('#tool-window');
  if (!handle || !state.toolWindow.floating || event.target.closest('button')) return;
  const rect = win.getBoundingClientRect();
  const offsetX = event.clientX - rect.left, offsetY = event.clientY - rect.top;
  const move = (e) => {
    state.toolWindow.rect.left = Math.max(0, Math.min(window.innerWidth - 80, e.clientX - offsetX));
    state.toolWindow.rect.top = Math.max(0, Math.min(window.innerHeight - 40, e.clientY - offsetY));
    win.style.left = `${state.toolWindow.rect.left}px`;
    win.style.top = `${state.toolWindow.rect.top}px`;
  };
  const stop = () => {
    document.removeEventListener('pointermove', move);
    document.removeEventListener('pointerup', stop);
    state.toolWindow.rect.width = win.offsetWidth;     // keep a size changed with the resize grip
    state.toolWindow.rect.height = win.offsetHeight;
  };
  document.addEventListener('pointermove', move);
  document.addEventListener('pointerup', stop);
});

// drag and drop a file anywhere on the page
let dragDepth = 0;
addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; $('#drop-zone').classList.add('is-active'); });
addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $('#drop-zone').classList.remove('is-active'); });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => {
  e.preventDefault();
  dragDepth = 0;
  $('#drop-zone').classList.remove('is-active');
  const file = e.dataTransfer.files[0];
  if (file) loadFile(file);
});

// ---------- boot ----------

function boot() {
  restoreLanguage();
  $('#app').innerHTML = SHELL;
  $('#file-input').addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) loadFile(file);
    e.target.value = '';
  });
  const fromHash = location.hash.slice(1);
  if (TAB_IDS.includes(fromHash)) state.tab = fromHash;
  state.toolWindow.open = SIDEBAR_TABS.has(state.tab) && window.innerWidth >= 760;
  addEventListener('hashchange', () => {
    const id = location.hash.slice(1);
    if (TAB_IDS.includes(id) && id !== state.tab) { state.tab = id; render({ keepScroll: false }); }
  });
  $('#drop-zone').textContent = t('app.drop');
  addEventListener('error', (event) => toast(event.message));
  setModelReadyHandler(() => { if (state.tab === 'regression') render(); });
  initDownloads().then((host) => { if (host && state.dataset) render(); });   // download buttons appear once a host answers
  loadSample();
}

boot();
