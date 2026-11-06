/**
 * Model results are cached per dataset and specification. Small datasets are fitted immediately;
 * large ones are fitted right after the browser has painted a "computing" state, then the page is
 * redrawn through the ready handler, so the UI never looks frozen.
 */
import { CONFIG } from '../config.js';
import { getLanguage } from '../i18n/index.js';
import { fitModel } from '../stats/model.js';

const PENDING = Symbol('pending');
const caches = new WeakMap();        // dataset → Map(key → model | PENDING); a new dataset object starts empty

let onReady = () => {};
export const setModelReadyHandler = (handler) => { onReady = handler; };

/** Stable cache key for a model specification (columns by name, plus the UI language for messages). */
export function specKey(spec) {
  const names = (cols) => (cols ?? []).map((c) => c.name);
  return JSON.stringify([
    getLanguage(), spec.y.name, names(spec.xs), spec.method, spec.log, spec.robust, spec.tau,
    spec.entity?.name ?? null, spec.cluster?.name ?? null, [...(spec.endogenous ?? [])], names(spec.instruments), names(spec.squares), names(spec.interaction),
  ]);
}

/**
 * @returns `{ model }` when the result is available now, or `{ pending: true }` while it is being computed.
 */
export function requestModel(dataset, spec) {
  if (!caches.has(dataset)) caches.set(dataset, new Map());
  const cache = caches.get(dataset);
  const key = specKey(spec);

  if (cache.has(key)) {
    const cached = cache.get(key);
    return cached === PENDING ? { pending: true } : { model: cached };
  }
  if (dataset.rowCount <= CONFIG.asyncRowLimit) {
    const model = fitModel(spec);
    cache.set(key, model);
    return { model };
  }
  cache.set(key, PENDING);
  setTimeout(() => {                                   // runs after the "computing" state has been painted
    let model;
    try { model = fitModel(spec); } catch (error) { console.error(error); model = { error: error.message }; }
    cache.set(key, model);
    onReady();
  }, 40);
  return { pending: true };
}
