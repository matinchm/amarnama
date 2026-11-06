/**
 * Minimal internationalization: Persian (fa, right-to-left) and English (en, left-to-right).
 * Use `t('namespace.key', { name: value })`; `{name}` placeholders are replaced by the given values.
 * Values may contain HTML that the caller has already escaped.
 */
import { en } from './en.js';
import { fa } from './fa.js';

const dictionaries = { fa, en };
const STORAGE_KEY = 'amarnama-language';

let language = 'fa';

export const LANGUAGES = [
  { id: 'fa', label: 'فا' },
  { id: 'en', label: 'EN' },
];

export const getLanguage = () => language;
export const getDirection = () => (language === 'fa' ? 'rtl' : 'ltr');

export function setLanguage(next) {
  if (!dictionaries[next]) return;
  language = next;
  try { localStorage.setItem(STORAGE_KEY, next); } catch { /* storage can be unavailable */ }
}

/** Restore the saved language (storage may be blocked, so every access is guarded). */
export function restoreLanguage() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved && dictionaries[saved]) language = saved;
  } catch { /* keep default */ }
}

/** Translate a key in a given language; falls back to Persian, then to the key itself. */
export function translate(lang, key, vars = {}) {
  const text = dictionaries[lang]?.[key] ?? dictionaries.fa[key] ?? key;
  return text.replace(/\{(\w+)\}/g, (_, name) => (vars[name] ?? `{${name}}`));
}

/** Translate a key in the current UI language. */
export const t = (key, vars) => translate(language, key, vars);
