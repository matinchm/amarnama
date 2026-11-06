/** Reading spreadsheet files in the browser (uses the SheetJS global `XLSX`). */

/** Parse an uploaded .xlsx / .xls / .ods / .csv file into a SheetJS workbook. */
export async function readWorkbook(file) {
  if (typeof XLSX === 'undefined') throw new Error('XLSX library is not loaded');
  if (/\.csv$/i.test(file.name)) {
    let text = await file.text();
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);   // strip BOM so Persian headers stay intact
    return XLSX.read(text, { type: 'string', cellDates: true });
  }
  return XLSX.read(await file.arrayBuffer(), { type: 'array', cellDates: true });
}

/** One sheet as an array of rows (first row = headers). */
export function sheetRows(workbook, sheetName) {
  return XLSX.utils.sheet_to_json(workbook.Sheets[sheetName], { header: 1, raw: true, defval: null, blankrows: false });
}
