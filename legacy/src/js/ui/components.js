/**
 * UI primitives modelled on shadcn/ui (Button, Badge, Card, Alert, Select, Switch, Table…).
 * Each returns an HTML string; styling lives in styles/components.css.
 * Interactive elements carry `data-action` (plus data-* params) and are wired up in app.js.
 */
import { dataAttrs, each, esc } from '../lib/html.js';

/** variant: default | secondary | outline | ghost | link — size: md | sm */
export function Button({ label, variant = 'default', size = 'md', action, data = {}, disabled = false }) {
  return `<button type="button" class="btn btn-${variant} btn-${size}" data-action="${action}" ${dataAttrs(data)} ${disabled ? 'disabled' : ''}>${label}</button>`;
}

/** variant: default | secondary | primary | success | warning | destructive | outline */
export const Badge = (label, variant = 'secondary') => `<span class="badge badge-${variant}">${label}</span>`;

/** `scrollKey` marks a card that scrolls on its own; its scroll position survives re-renders. */
export function Card({ title = '', description = '', actions = '', body = '', className = '', scrollKey = '' }) {
  const header = title || description || actions
    ? `<div class="card-header"><div>${title ? `<h3 class="card-title">${title}</h3>` : ''}${description ? `<p class="card-description">${description}</p>` : ''}</div>${actions}</div>`
    : '';
  return `<section class="card ${className}" ${scrollKey ? `data-scroll-key="${scrollKey}"` : ''}>${header}<div class="card-content">${body}</div></section>`;
}

/** tone: default | info | success | warning | destructive */
export const Alert = ({ tone = 'default', body, action = '' }) =>
  `<div class="alert alert-${tone}" role="alert"><div class="alert-body">${body}</div>${action}</div>`;

/** Key figure with a label and optional hint. */
export const Stat = ({ label, value, hint = '' }) =>
  `<div class="card stat"><span class="stat-label">${label}</span><span class="stat-value num">${value}</span>${hint ? `<span class="stat-hint">${hint}</span>` : ''}</div>`;

/** Native select with shadcn styling. options: [{ value, label }] */
export function Select({ id, value, options, action, label = '', compact = false }) {
  const opts = each(options, (o) => `<option value="${esc(o.value)}" ${String(o.value) === String(value) ? 'selected' : ''}>${esc(o.label)}</option>`);
  return `<div class="field">${label ? `<label class="label" for="${id}">${label}</label>` : ''}<select id="${id}" class="select ${compact ? 'select-sm' : ''}" data-action="${action}">${opts}</select></div>`;
}

export function Switch({ id, label, checked, disabled = false, action }) {
  return `<label class="switch-row" for="${id}"><input type="checkbox" role="switch" class="switch" id="${id}" data-action="${action}" ${checked ? 'checked' : ''} ${disabled ? 'disabled' : ''}><span>${label}</span></label>`;
}

/** Pill that toggles a variable in or out of a selection. */
export const ToggleChip = ({ label, pressed, action, data, mark = '', hidden = false }) =>
  `<button type="button" class="chip" aria-pressed="${pressed}" data-action="${action}" ${dataAttrs(data)} ${hidden ? 'hidden' : ''}>${mark}${label}</button>`;

/**
 * columns: [{ label, numeric?: boolean, strong?: boolean }]
 * rows:    [{ cells: string[], action?, data?, selected? }]  (cells are HTML)
 */
export function Table({ columns, rows }) {
  const cellClass = (c) => `${c.numeric ? 'num-col' : ''} ${c.strong ? 'strong-col' : ''}`;
  const head = each(columns, (c) => `<th class="${cellClass(c)}">${c.label}</th>`);
  const body = each(rows, (r) => {
    const attrs = r.action ? `class="is-link ${r.selected ? 'is-selected' : ''}" data-action="${r.action}" ${dataAttrs(r.data)}` : '';
    const cells = r.cells.map((cell, i) => `<td class="${cellClass(columns[i])}">${cell}</td>`).join('');
    return `<tr ${attrs}>${cells}</tr>`;
  });
  return `<div class="table-wrap"><table class="table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

export const EmptyState = (text) => `<div class="empty">${text}</div>`;

/** Collapsible section for advanced content. */
export const Disclosure = (summary, body) => `<details class="disclosure"><summary>${summary}</summary><div class="disclosure-body">${body}</div></details>`;
