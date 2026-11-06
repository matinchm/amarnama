/** Tiny helpers for building HTML strings safely. */
import { fmt } from './format.js';

const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };

/** Escape user-provided text (column names, cell values) for HTML. */
export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ESCAPES[c]);

/** Isolate mixed-direction text (e.g. English column names inside Persian sentences). */
export const bdi = (s) => `<bdi>${esc(s)}</bdi>`;

/** Monospace, left-to-right number. */
export const num = (x, digits) => `<span class="num">${fmt(x, digits)}</span>`;

/** Map items to HTML and join. */
export const each = (items, render) => items.map(render).join('');

/** Serialize an object into data-* attributes. */
export const dataAttrs = (data = {}) =>
  Object.entries(data).map(([k, v]) => `data-${k}="${esc(v)}"`).join(' ');
