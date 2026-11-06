/**
 * One table description, many output formats.
 *
 * A table spec is:
 *   { title, sheetName?, columns: [{ label, align?: 'left'|'right', machineOnly? }], rows: [[cell]], notes: [string] }
 * where each cell is { display, value }: `display` is what people read (e.g. "1.57***"),
 * `value` is what spreadsheets get (e.g. 1.5672). Columns marked machineOnly (such as a separate
 * significance column) appear only in Excel/CSV/TSV.
 */
import { esc } from '../lib/html.js';

/** Formats offered in the UI. 'xlsx' is copied as tab-separated text and downloaded as a real workbook. */
export const EXPORT_FORMATS = ['xlsx', 'csv', 'latex', 'markdown', 'text'];

const FILE_TYPES = {
  xlsx: { extension: 'xlsx', mime: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' },
  csv: { extension: 'csv', mime: 'text/csv;charset=utf-8' },
  latex: { extension: 'tex', mime: 'application/x-tex;charset=utf-8' },
  markdown: { extension: 'md', mime: 'text/markdown;charset=utf-8' },
  text: { extension: 'txt', mime: 'text/plain;charset=utf-8' },
};
export const fileExtension = (format) => FILE_TYPES[format].extension;

/** A cell: readable text plus the raw value for spreadsheets. Numbers keep 6 significant digits. */
export function cell(display, value = display) {
  const raw = typeof value === 'number' && Number.isFinite(value) ? Number(value.toPrecision(6)) : value ?? '';
  return { display: display ?? '', value: raw };
}

function visibleColumns(spec, machine) {
  return spec.columns.map((column, index) => ({ column, index })).filter(({ column }) => machine || !column.machineOnly);
}

/** Matrix of strings for human-readable formats, or raw values for machine formats. */
function matrix(spec, machine) {
  const cols = visibleColumns(spec, machine);
  return {
    header: cols.map(({ column }) => column.label),
    align: cols.map(({ column }) => column.align ?? 'right'),
    rows: spec.rows.map((row) => cols.map(({ index }) => (machine ? row[index].value : row[index].display))),
  };
}

// ---------- text renderers ----------

const csvCell = (v) => { const s = String(v ?? ''); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
const latexEscape = (s) => String(s).replace(/([&%$#_{}])/g, '\\$1').replace(/</g, '$<$').replace(/>/g, '$>$');
const latexCell = (s) => latexEscape(s).replace(/(\*+)$/, '\\textsuperscript{$1}');   // stars as superscripts
const markdownCell = (s) => String(s).replace(/\*/g, '\\*').replace(/\|/g, '\\|');

function plainText(spec) {
  const { header, align, rows } = matrix(spec, false);
  const widths = header.map((h, j) => Math.max(String(h).length, ...rows.map((r) => String(r[j]).length)));
  const line = (cells) => cells.map((c, j) => (align[j] === 'left' ? String(c).padEnd(widths[j]) : String(c).padStart(widths[j]))).join('  ');
  const rule = '-'.repeat(widths.reduce((a, b) => a + b, 0) + 2 * (widths.length - 1));
  return [spec.title, rule, line(header), rule, ...rows.map(line), rule, ...spec.notes].join('\n');
}

function markdown(spec) {
  const { header, align, rows } = matrix(spec, false);
  return [
    `**${markdownCell(spec.title)}**`, '',
    `| ${header.map(markdownCell).join(' | ')} |`,
    `|${align.map((a) => (a === 'left' ? ':---' : '---:')).join('|')}|`,
    ...rows.map((r) => `| ${r.map(markdownCell).join(' | ')} |`),
    '', ...spec.notes.map((n) => `${markdownCell(n)}  `),
  ].join('\n');
}

function latex(spec) {
  const { header, align, rows } = matrix(spec, false);
  return [
    '% requires \\usepackage{booktabs}',
    '\\begin{table}[htbp]', '\\centering', `\\caption{${latexEscape(spec.title)}}`,
    `\\begin{tabular}{${align.map((a) => (a === 'left' ? 'l' : 'r')).join('')}}`, '\\toprule',
    `${header.map(latexEscape).join(' & ')} \\\\`, '\\midrule',
    ...rows.map((r) => `${r.map(latexCell).join(' & ')} \\\\`),
    '\\bottomrule', '\\end{tabular}',
    ...(spec.notes.length ? [`\\par\\smallskip\\footnotesize ${spec.notes.map(latexEscape).join('\\\\ ')}`] : []),
    '\\end{table}',
  ].join('\n');
}

function delimited(spec, separator) {
  const { header, rows } = matrix(spec, true);
  const encode = separator === ',' ? csvCell : (v) => String(v ?? '').replace(/\t/g, ' ');
  return [header, ...rows].map((r) => r.map(encode).join(separator)).join('\n');
}

/** HTML table for the downloadable report (styles live in the report document). */
export function htmlTable(spec) {
  const { header, align, rows } = matrix(spec, false);
  const td = (tag, v, j) => `<${tag} class="${align[j]}">${esc(v)}</${tag}>`;
  return `<table><caption>${esc(spec.title)}</caption><thead><tr>${header.map((h, j) => td('th', h, j)).join('')}</tr></thead>`
    + `<tbody>${rows.map((r) => `<tr>${r.map((v, j) => td('td', v, j)).join('')}</tr>`).join('')}</tbody></table>`
    + (spec.notes.length ? `<p class="notes">${spec.notes.map(esc).join('<br>')}</p>` : '');
}

/** Text version of a table, for the preview box and the clipboard. Excel is copied as tab-separated text. */
export function renderTable(spec, format) {
  switch (format) {
    case 'xlsx': return [spec.title, delimited(spec, '\t'), ...spec.notes].join('\n');
    case 'csv': return delimited(spec, ',');
    case 'latex': return latex(spec);
    case 'markdown': return markdown(spec);
    default: return plainText(spec);
  }
}

/** A real file for download. Excel files are built with the SheetJS global `XLSX`. */
export function tableFile(spec, format, baseName) {
  const { extension, mime } = FILE_TYPES[format];
  const filename = `${baseName}.${extension}`;
  if (format !== 'xlsx') return { filename, mime, data: (format === 'csv' ? '\ufeff' : '') + renderTable(spec, format) };   // BOM: Excel reads UTF-8 CSV correctly
  if (typeof XLSX === 'undefined') throw new Error('XLSX library is not loaded');
  const { header, rows } = matrix(spec, true);
  const sheet = XLSX.utils.aoa_to_sheet([[spec.title], [], header, ...rows, [], ...spec.notes.map((n) => [n])]);
  sheet['!cols'] = header.map((h, j) => ({ wch: Math.min(40, Math.max(String(h).length, ...rows.map((r) => String(r[j] ?? '').length)) + 2) }));
  const book = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(book, sheet, (spec.sheetName ?? 'Table').slice(0, 31));
  return { filename, mime, data: XLSX.write(book, { type: 'array', bookType: 'xlsx' }) };
}
