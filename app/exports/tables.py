"""One table description, many output formats.

A table spec is {title, sheet, columns: [{label, align, machine_only?}], rows: [[cell]], notes: [str]} where a cell is
{display, value}: `display` is what people read ("1.57***"), `value` is what spreadsheets get (1.5672).
Columns marked machine_only (a separate significance column) appear only in Excel/CSV.
"""

import csv
import io
import math
import re

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

FORMATS = ("xlsx", "csv", "latex", "markdown", "text")
FILE_TYPES = {
    "xlsx": ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    "csv": ("csv", "text/csv; charset=utf-8"),
    "latex": ("tex", "application/x-tex; charset=utf-8"),
    "markdown": ("md", "text/markdown; charset=utf-8"),
    "text": ("txt", "text/plain; charset=utf-8"),
}


def cell(display: object, value: object = None) -> dict:
    raw = display if value is None else value
    if isinstance(raw, float):
        raw = float(f"{raw:.6g}") if math.isfinite(raw) else ""
    return {"display": "" if display is None else str(display), "value": raw}


def _matrix(spec: dict, machine: bool) -> tuple[list[str], list[str], list[list]]:
    columns = [(i, c) for i, c in enumerate(spec["columns"]) if machine or not c.get("machine_only")]
    header = [c["label"] for _, c in columns]
    align = [c.get("align", "right") for _, c in columns]
    rows = [[row[i]["value" if machine else "display"] for i, _ in columns] for row in spec["rows"]]
    return header, align, rows


def _latex_escape(text: object) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", str(text)).replace("<", "$<$").replace(">", "$>$")


def _latex_cell(text: object) -> str:
    return re.sub(r"(\*+)$", r"\\textsuperscript{\1}", _latex_escape(text))


def _markdown_cell(text: object) -> str:
    return str(text).replace("*", r"\*").replace("|", r"\|")


def _plain(spec: dict) -> str:
    header, align, rows = _matrix(spec, False)
    widths = [max(len(str(h)), *(len(str(r[j])) for r in rows)) for j, h in enumerate(header)]

    def line(cells) -> str:
        return "  ".join(str(c).ljust(widths[j]) if align[j] == "left" else str(c).rjust(widths[j]) for j, c in enumerate(cells))

    rule = "-" * (sum(widths) + 2 * (len(widths) - 1))
    return "\n".join([spec["title"], rule, line(header), rule, *map(line, rows), rule, *spec["notes"]])


def _markdown(spec: dict) -> str:
    header, align, rows = _matrix(spec, False)
    lines = [f"**{_markdown_cell(spec['title'])}**", "", "| " + " | ".join(map(_markdown_cell, header)) + " |",
             "|" + "|".join(":---" if a == "left" else "---:" for a in align) + "|"]
    lines += ["| " + " | ".join(map(_markdown_cell, r)) + " |" for r in rows]
    return "\n".join([*lines, "", *(f"{_markdown_cell(n)}  " for n in spec["notes"])])


def _latex(spec: dict) -> str:
    header, align, rows = _matrix(spec, False)
    lines = ["% requires \\usepackage{booktabs}", "\\begin{table}[htbp]", "\\centering", f"\\caption{{{_latex_escape(spec['title'])}}}",
             "\\begin{tabular}{" + "".join("l" if a == "left" else "r" for a in align) + "}", "\\toprule",
             " & ".join(map(_latex_escape, header)) + " \\\\", "\\midrule"]
    lines += [" & ".join(map(_latex_cell, r)) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    if spec["notes"]:
        lines.append("\\par\\smallskip\\footnotesize " + "\\\\ ".join(map(_latex_escape, spec["notes"])))
    lines.append("\\end{table}")
    return "\n".join(lines)


def _delimited(spec: dict, delimiter: str) -> str:
    header, _, rows = _matrix(spec, True)
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def render_text(spec: dict, fmt: str) -> str:
    """Text version for the preview box and the clipboard (Excel is copied as tab-separated text)."""
    if fmt == "xlsx":
        return "\n".join([spec["title"], _delimited(spec, "\t").rstrip("\n"), *spec["notes"]])
    if fmt == "csv":
        return _delimited(spec, ",")
    if fmt == "latex":
        return _latex(spec)
    if fmt == "markdown":
        return _markdown(spec)
    return _plain(spec)


def render_file(spec: dict, fmt: str) -> tuple[bytes, str, str]:
    """(content, extension, media type) of a downloadable file."""
    extension, media_type = FILE_TYPES[fmt]
    if fmt != "xlsx":
        prefix = "\ufeff" if fmt == "csv" else ""                 # BOM: Excel then reads UTF-8 CSV correctly
        return (prefix + render_text(spec, fmt)).encode("utf-8"), extension, media_type
    header, _, rows = _matrix(spec, True)
    book = Workbook()
    sheet = book.active
    sheet.title = spec.get("sheet", "Table")[:31]
    sheet.append([spec["title"]])
    sheet["A1"].font = Font(bold=True)
    sheet.append([])
    sheet.append(header)
    for c in sheet[3]:
        c.font = Font(bold=True)
    for row in rows:
        sheet.append(row)
    sheet.append([])
    for note in spec["notes"]:
        sheet.append([note])
    for j, label in enumerate(header, start=1):
        width = max(len(str(label)), *(len(str(r[j - 1])) for r in rows)) if rows else len(str(label))
        sheet.column_dimensions[get_column_letter(j)].width = min(40, width + 2)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue(), extension, media_type


def html_table(spec: dict) -> str:
    """Plain HTML table for the downloadable report."""
    from markupsafe import escape

    header, align, rows = _matrix(spec, False)
    head = "".join(f'<th class="{a}">{escape(h)}</th>' for h, a in zip(header, align, strict=True))
    body = "".join("<tr>" + "".join(f'<td class="{a}">{escape(v)}</td>' for v, a in zip(r, align, strict=True)) + "</tr>" for r in rows)
    notes = f'<p class="notes">{"<br>".join(str(escape(n)) for n in spec["notes"])}</p>' if spec["notes"] else ""
    return f"<table><caption>{escape(spec['title'])}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>{notes}"
