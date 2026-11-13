"""Table specs (see tables.py) for regression output and descriptive statistics.
Exports use English labels, the convention for papers."""

import math

from app.core.formatting import fmt, fmt_p, stars
from app.core.i18n import translate
from app.exports.tables import cell
from app.regression.methods import uses_t_statistic

STAR_NOTE = "*** p<0.001, ** p<0.01, * p<0.05"
SE_SHORT = {"classic": "conventional", "robust": "robust", "cluster": "clustered", "kernel": "kernel", "none": "none"}


def method_name(method: str) -> str:
    return translate("en", f"method.{method}")


def se_note(se_type: str, cluster: dict | None) -> str:
    if se_type == "cluster":
        return f"Standard errors clustered by {cluster['name']} ({cluster['count']} clusters)" if cluster else "Standard errors clustered by entity"
    return {"robust": "Robust (sandwich) standard errors", "kernel": "Quantile-regression (kernel) standard errors",
            "none": "No standard errors (penalized estimator)"}.get(se_type, "Conventional standard errors")


def _num(value: float | None, digits: int = 4) -> dict:
    return cell(fmt(value, digits), value if value is not None and math.isfinite(value) else "")


def fit_note(model: dict) -> str:
    f = model["fit"]
    parts = [f"N = {model['n']}"]
    if model["method"] == "fe":
        parts += [f"Within R2 = {fmt(f['r2'], 3)}", f"Entities = {f['groups']}"]
    elif f.get("r2") is not None:
        parts.append(f"R2 = {fmt(f['r2'], 3)}")
    if f.get("adj") is not None:
        parts.append(f"Adj. R2 = {fmt(f['adj'], 3)}")
    if f.get("pseudo") is not None:
        parts.append(f"Pseudo R2 = {fmt(f['pseudo'], 3)}")
    if f.get("F") is not None:
        parts.append(f"F({f['df1']}, {f['df2']}) = {fmt(f['F'], 4)}")
    if f.get("lr") is not None:
        parts.append(f"LR chi2({f['df1']}) = {fmt(f['lr'], 4)}")
    if f.get("aic") is not None:
        parts += [f"AIC = {fmt(f['aic'], 6)}", f"BIC = {fmt(f['bic'], 6)}"]
    if model["method"] == "quantile":
        parts.append(f"tau = {f['tau']}")
    if f.get("auc") is not None:
        parts.append(f"AUC = {fmt(f['auc'], 3)}")
    if f.get("firstStageF") is not None:
        parts.append(f"First-stage F = {fmt(f['firstStageF'], 4)}")
    return ", ".join(parts)


def _row_name(row: dict) -> str:
    return row["name"] if row["meta"] else "_cons"


def coefficient_spec(model: dict) -> dict:
    title = f"{method_name(model['method'])}. Dependent variable: {model['y']['name']}{' (log)' if model['log'] else ''}"
    if model["family"] == "penalized":
        return {
            "title": title, "sheet": "Coefficients",
            "columns": [{"label": "Variable", "align": "left"}, {"label": "Coef."}, {"label": "Std. effect"}, {"label": "Status", "align": "left"}],
            "rows": [[cell(_row_name(r)), _num(r["b"]), _num(r.get("sb"), 3) if r["meta"] else cell(""),
                      cell(("kept" if r.get("selected") else "dropped") if r["meta"] else "")] for r in model["rows"]],
            "notes": [fit_note(model), f"lambda = {fmt(model['fit']['lambda'], 4)} (5-fold cross-validation)"],
        }
    grouped = model["family"] == "multinomial"
    stat = "t" if uses_t_statistic(model["method"]) else "z"
    ratio = model.get("ratio_label")
    has_effect = any("effect" in r for r in model["rows"])
    columns = [*([{"label": "Outcome", "align": "left"}] if grouped else []),
               {"label": "Variable", "align": "left"}, {"label": "Coef."}, {"label": "Std. Err."}, {"label": stat}, {"label": f"P>|{stat}|"},
               {"label": "95% CI low"}, {"label": "95% CI high"},
               *([{"label": ratio}] if ratio else []), *([{"label": "AME"}] if has_effect else []),
               {"label": "Sig.", "align": "left", "machine_only": True}]
    rows = []
    for r in model["rows"]:
        rows.append([
            *([cell(r["group"])] if grouped else []),
            cell(_row_name(r)), cell(f"{fmt(r['b'], 4)}{stars(r['p'])}", r["b"]), _num(r["se"]), _num(r["stat"], 3),
            cell(fmt_p(r["p"]), r["p"]), _num(r["lo"]), _num(r["hi"]),
            *([_num(r["ratio"]) if "ratio" in r else cell("")] if ratio else []),
            *([_num(r["effect"]) if "effect" in r else cell("")] if has_effect else []),
            cell(stars(r["p"])),
        ])
    notes = [fit_note(model), se_note(model["se_type"], model.get("cluster")), STAR_NOTE]
    if grouped:
        notes.append(f"Base outcome: {model.get('reference')}")
    if has_effect:
        notes.append("AME: average marginal effect on the expected count" if model["family"] == "count" else "AME: average marginal effect on the probability")
    return {"title": title, "sheet": "Coefficients", "columns": columns, "rows": rows, "notes": notes}


def comparison_spec(snapshots: list[dict]) -> dict:
    """esttab-style: coefficient with stars, standard error in parentheses below."""
    keys: list[str] = []
    for s in snapshots:
        for r in s["rows"]:
            if r["export_key"] not in keys:
                keys.append(r["export_key"])
    rows = []
    for key in keys:
        found = [next((r for r in s["rows"] if r["export_key"] == key), None) for s in snapshots]
        rows.append([cell(key), *(cell(f"{fmt(r['b'], 4)}{stars(r['p'])}", r["b"]) if r else cell("") for r in found)])
        rows.append([cell(""), *(cell(f"({fmt(r['se'], 4)})", r["se"]) if r and r["se"] is not None and math.isfinite(r["se"]) else cell("") for r in found)])

    def footer(label: str, pick) -> None:
        rows.append([cell(label), *(pick(s) for s in snapshots)])

    footer("Dependent variable", lambda s: cell(s["outcome"]))
    footer("Method", lambda s: cell(method_name(s["method"])))
    footer("N", lambda s: cell(str(s["n"]), s["n"]))
    footer("R2 / Pseudo R2", lambda s: _num(s["fit"].get("r2") if s["fit"].get("r2") is not None else s["fit"].get("pseudo"), 3))
    footer("AIC", lambda s: _num(s["fit"].get("aic"), 6) if s["fit"].get("aic") is not None else cell(""))
    footer("BIC", lambda s: _num(s["fit"].get("bic"), 6) if s["fit"].get("bic") is not None else cell(""))
    footer("Std. errors", lambda s: cell(SE_SHORT.get(s["se_type"], s["se_type"])))
    return {"title": "Model comparison", "sheet": "Comparison",
            "columns": [{"label": "", "align": "left"}, *({"label": f"({s['label']})"} for s in snapshots)],
            "rows": rows, "notes": ["Standard errors in parentheses", STAR_NOTE]}


def joint_tests_spec(model: dict) -> dict:
    return {"title": "Joint significance of categorical variables", "sheet": "Joint tests",
            "columns": [{"label": "Variable", "align": "left"}, {"label": "Test", "align": "left"}, {"label": "df"}, {"label": "Statistic"}, {"label": "p"}],
            "rows": [[cell(j["name"]), cell(j["test"]), cell(str(j["q"]), j["q"]), _num(j["stat"]), cell(fmt_p(j["p"]), j["p"])] for j in model["joint_tests"]],
            "notes": ["H0: all levels of the variable have zero effect"]}


def descriptives_spec(rows: list[dict], dataset_name: str) -> dict:
    numeric = [r for r in rows if not r["categorical"]]
    return {"title": f"Descriptive statistics: {dataset_name}", "sheet": "Descriptives",
            "columns": [{"label": "Variable", "align": "left"}, {"label": "N"}, {"label": "Mean"}, {"label": "Std. dev."},
                        {"label": "Min"}, {"label": "Median"}, {"label": "Max"}],
            "rows": [[cell(f"{r['column']} (= {r['positive']})" if r.get("binary") else r["column"]), cell(str(r["n"]), r["n"]),
                      _num(r["mean"]), _num(r["sd"]), _num(r["min"]), _num(r["median"]), _num(r["max"])] for r in numeric],
            "notes": ["Binary variables: the mean is the share of the level shown in parentheses."]}
