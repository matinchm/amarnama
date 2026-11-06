/** The loaded dataset as an Excel workbook (types are kept: numbers stay numbers, dates stay dates). */
export function datasetWorkbook(dataset) {
  if (typeof XLSX === 'undefined') throw new Error('XLSX library is not loaded');
  const header = dataset.columns.map((c) => c.name);
  const rows = Array.from({ length: dataset.rowCount }, (_, i) => dataset.columns.map((c) => c.raw[i] ?? null));
  const book = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(book, XLSX.utils.aoa_to_sheet([header, ...rows], { cellDates: true }), 'Data');
  return XLSX.write(book, { type: 'array', bookType: 'xlsx' });
}
