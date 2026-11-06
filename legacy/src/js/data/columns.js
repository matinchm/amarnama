/**
 * Column parsing and automatic type detection.
 *
 * A column is built from raw spreadsheet cells and gets:
 *   type    numeric | ordinal | binary | categorical | date | id | text | constant | empty
 *   num     Float64Array (NaN = missing) for numeric, ordinal, binary (0/1) and date columns
 *   cat     array of strings (null = missing) for binary, categorical and ordinal columns
 *   levels  category labels; for binary columns [reference, positive]
 */

const MISSING_TOKENS = new Set(['', 'na', 'n/a', 'nan', 'null', 'none', '-', '—', '#n/a', 'نامشخص']);
const ID_NAME = /(^|[\s_\-.])(id|code|no|num|number|index|ردیف|کد|شماره|شناسه)($|[\s_\-.])|^(id|کد)/i;
/** Names that end or start with id/key mark identifiers even when the values repeat (panel data). */
const KEY_NAME = /(^|[_\-.\s])(id|key|pkey|uid|code|کد|شناسه)$|^(id|key|pkey)[_\-.\s\d]/i;
const DATE_TEXT = /^\d{2,4}[-/.]\d{1,2}[-/.]\d{1,4}$/;
const YES_TEXT = /^(بله|آری|دارد|مثبت|yes|y|true|positive)$/i;

const MAX_ORDINAL_LEVELS = 7;
const MAX_CATEGORY_LEVELS = 40;
const MIN_ROWS_FOR_ID = 10;

/** Types that can be used in models and comparisons. */
const USABLE_TYPES = ['numeric', 'ordinal', 'binary', 'categorical'];
export const isUsable = (col) => USABLE_TYPES.includes(col.type);
export const isNumeric = (col) => col.type === 'numeric' || col.type === 'ordinal';
export const isCategorical = (col) => col.type === 'binary' || col.type === 'categorical';

// ---------- cell parsing ----------

const PERSIAN_DIGITS = '۰۱۲۳۴۵۶۷۸۹';
const ARABIC_DIGITS = '٠١٢٣٤٥٦٧٨٩';

/** Convert Persian/Arabic digits and separators to ASCII. */
function normalizeDigits(text) {
  return text
    .replace(/[۰-۹]/g, (d) => PERSIAN_DIGITS.indexOf(d))
    .replace(/[٠-٩]/g, (d) => ARABIC_DIGITS.indexOf(d))
    .replace(/٫/g, '.')
    .replace(/[٬،]/g, ',');
}

function isMissingCell(v) {
  if (v === null || v === undefined) return true;
  if (typeof v === 'number') return Number.isNaN(v);
  if (v instanceof Date) return Number.isNaN(v.getTime());
  return MISSING_TOKENS.has(String(v).trim().toLowerCase());
}

/** Parse a cell as a number; NaN when it is not numeric. */
function parseNumber(v) {
  if (typeof v === 'number') return v;
  if (typeof v === 'boolean') return NaN;
  let text = normalizeDigits(String(v).trim());
  if (/^[-+]?\d{1,3}(,\d{3})+(\.\d+)?$/.test(text)) text = text.replace(/,/g, '');
  return /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(text) ? parseFloat(text) : NaN;
}

/** First pass over the raw cells: numeric parse, text form and counts per kind. */
function scanCells(raw) {
  const n = raw.length;
  const scan = { nums: new Float64Array(n).fill(NaN), texts: new Array(n).fill(null), filled: 0, numeric: 0, dates: 0 };
  raw.forEach((v, i) => {
    if (isMissingCell(v)) return;
    scan.filled++;
    if (v instanceof Date) {
      scan.dates++;
      scan.nums[i] = v.getTime();
      scan.texts[i] = v.toISOString().slice(0, 10);
      return;
    }
    const text = String(v).trim();
    scan.texts[i] = text;
    const x = parseNumber(v);
    if (!Number.isNaN(x)) { scan.nums[i] = x; scan.numeric++; }
    else if (DATE_TEXT.test(normalizeDigits(text))) scan.dates++;
  });
  return scan;
}

/** Decide how to read a column: 'date', 'n' (numeric family) or 'c' (categories), unless the user forced a type. */
function chooseMode(scan, forced) {
  if (forced && forced !== 'auto') return forced;
  if (scan.dates / scan.filled > 0.9) return 'date';
  return scan.numeric / scan.filled >= 0.95 ? 'n' : 'c';
}

const countBy = (items) => {
  const counts = {};
  for (const s of items) if (s !== null) counts[s] = (counts[s] || 0) + 1;
  return counts;
};

// ---------- builders per kind ----------

function buildDate(col, scan) {
  col.type = 'date';
  col.num = scan.nums;
  scan.texts.forEach((text, i) => {
    if (text !== null && !Number.isFinite(scan.nums[i])) {
      const t = Date.parse(normalizeDigits(text).replace(/[./]/g, '-'));
      scan.nums[i] = Number.isNaN(t) ? NaN : t;
    }
  });
  col.nUnique = new Set(scan.texts.filter(Boolean)).size;
}

function isSequential(sortedUnique) {
  return sortedUnique.every((v, i) => i === 0 || v - sortedUnique[i - 1] === 1);
}

function buildNumericFamily(col, scan, mode) {
  const { nums, texts } = scan;
  const values = [];
  nums.forEach((v, i) => { if (Number.isFinite(v)) values.push(v); else texts[i] = null; });
  col.nMissing = col.n - values.length;
  if (!values.length) return;

  const unique = [...new Set(values)].sort((a, b) => a - b);
  col.nUnique = unique.length;
  col.num = nums;
  const auto = mode === 'n';
  const allIntegers = values.every(Number.isInteger);

  if (unique.length <= 1) { col.type = 'constant'; return; }
  if (auto && unique.length === 2) {
    col.type = 'binary';
    col.levels = unique.map(String);
    col.num = nums.map((v) => (Number.isFinite(v) ? (v === unique[1] ? 1 : 0) : NaN));
    col.cat = Array.from(nums, (v) => (Number.isFinite(v) ? col.levels[v === unique[1] ? 1 : 0] : null));
    col.counts = countBy(col.cat);
    return;
  }
  const uniqueIds = unique.length === values.length && values.length >= MIN_ROWS_FOR_ID && (ID_NAME.test(col.name) || isSequential(unique));
  const repeatedKey = KEY_NAME.test(col.name) && unique.length > 2;
  const looksLikeId = auto && allIntegers && (uniqueIds || repeatedKey);
  if (looksLikeId) { col.type = 'id'; return; }

  const looksOrdinal = auto && allIntegers && unique.length <= MAX_ORDINAL_LEVELS && values.length >= 15;
  if (mode === 'ordinal' || looksOrdinal) {
    col.type = 'ordinal';
    col.levels = unique.map(String);
    col.cat = Array.from(nums, (v) => (Number.isFinite(v) ? String(v) : null));
    col.counts = countBy(col.cat);
    return;
  }
  col.type = 'numeric';
}

/** For two-level text columns the "positive" level is a yes-like word, otherwise the minority. */
function binaryLevels(sortedByFrequency) {
  const positive = sortedByFrequency.find((k) => YES_TEXT.test(k)) ?? sortedByFrequency[1];
  return [sortedByFrequency.find((k) => k !== positive), positive];
}

function buildCategorical(col, scan, mode) {
  const { texts } = scan;
  col.cat = texts;
  col.counts = countBy(texts);
  const keys = Object.keys(col.counts).sort((a, b) => col.counts[b] - col.counts[a]);
  col.nUnique = keys.length;
  if (keys.length <= 1) { col.type = 'constant'; return; }

  if (mode === 'c') {
    if (keys.length === 2) {
      col.type = 'binary';
      col.levels = binaryLevels(keys);
      col.num = Float64Array.from(texts, (t) => (t === null ? NaN : t === col.levels[1] ? 1 : 0));
      return;
    }
    const nearlyUnique = keys.length / scan.filled > 0.9 && keys.length > 12;
    if (nearlyUnique) { col.type = ID_NAME.test(col.name) ? 'id' : 'text'; return; }
    if (keys.length > MAX_CATEGORY_LEVELS) { col.type = 'text'; return; }
  }
  col.type = 'categorical';
  col.levels = keys;
}

/**
 * Build a typed column from raw cells.
 * @param {string} name
 * @param {Array} raw      cell values
 * @param {string} [forced] 'auto' | 'numeric' | 'ordinal' | 'categorical' | 'ignore'
 */
export function buildColumn(name, raw, forced = 'auto') {
  const col = {
    name, raw, n: raw.length, forced, type: 'empty',
    num: null, cat: null, levels: [], counts: {}, nMissing: 0, nUnique: 0,
  };
  const scan = scanCells(raw);
  col.nMissing = col.n - scan.filled;
  if (!scan.filled) return col;

  const mode = chooseMode(scan, forced);
  if (mode === 'ignore') { col.type = 'id'; col.num = scan.nums; }
  else if (mode === 'date') buildDate(col, scan);
  else if (mode === 'n' || mode === 'numeric' || mode === 'ordinal') buildNumericFamily(col, scan, mode);
  else buildCategorical(col, scan, mode);
  return col;
}
