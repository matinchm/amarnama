"""Turns a fitted model into what people read: a verdict, key figures, plain-language interpretation,
cautions and next steps. Everything goes through t(), so it follows the request language."""

import math

from markupsafe import Markup

from app.core.formatting import fmt, fmt_p, fmt_percent
from app.core.html import bdi
from app.core.i18n import t
from app.regression.methods import uses_t_statistic


def _sig_word(p: float) -> str:
    return t("word.significant") if p < 0.05 else t("word.notSignificant")


def _pct(x: float) -> str:
    return fmt_percent(fmt(x, 3))


def _m(text: str) -> Markup:
    return Markup(text)


# ---------- headline ----------

def method_label(method: str) -> str:
    return t(f"method.{method}")


def method_rationale(method: str, outcome) -> Markup:
    key = "why.lpm" if method == "ols" and outcome.type == "binary" else f"why.{method}"
    return _m(t(key, y=bdi(outcome.name)))


def se_description(model: dict) -> str:
    se_type = model["se_type"]
    if se_type == "cluster":
        cluster = model.get("cluster")
        return t("se.cluster", name=cluster["name"], count=cluster["count"]) if cluster else t("se.entity")
    return t(f"se.{se_type}")


def model_summary(model: dict) -> Markup:
    y, f, method = bdi(model["y"]["name"]), model["fit"], method_label(model["method"])
    levels = model["y"].get("levels") or ["", ""]
    match_ = model["method"]
    if match_ == "ols":
        text = t("sum.ols", y=y, r2=_pct(f["r2"] * 100), sig=_sig_word(f["pF"]))
    elif match_ == "quantile":
        text = t("sum.quantile", y=y, tau=f["tau"], pseudo=fmt(f["pseudo"], 3))
    elif match_ == "fe":
        text = t("sum.fe", y=y, groups=f["groups"], r2=fmt(f["r2"], 3))
    elif match_ == "iv":
        text = t("sum.iv", y=y, f=fmt(f["firstStageF"], 3))
    elif match_ in ("lasso", "ridge", "enet"):
        text = t("sum.penalized", method=method, selected=f["selected"], total=f["total"], **{"lambda": fmt(f["lambda"], 3)}, r2=fmt(f["r2"], 3))
    elif match_ in ("logit", "probit", "cloglog"):
        text = t("sum.binary", method=method, y=y, level=bdi(levels[1]), sig=_sig_word(f["pLR"]), acc=_pct(f["acc"] * 100), base=_pct(f["base"] * 100))
    elif model["family"] == "count":
        text = t("sum.count", method=method, y=y, sig=_sig_word(f["pLR"]), pseudo=fmt(f["pseudo"], 3))
    elif model["family"] == "ordinal":
        text = t("sum.ordinal", method=method, y=y, sig=_sig_word(f["pLR"]), acc=_pct(f["acc"] * 100), base=_pct(f["base"] * 100))
    elif model["family"] == "linear":
        text = t("sum.linear", method=method, y=y, r2=fmt(f.get("r2", 0), 3))
    else:
        text = t("sum.multinomial", y=y, ref=bdi(model.get("reference", "")), sig=_sig_word(f["pLR"]), acc=_pct(f["acc"] * 100), base=_pct(f["base"] * 100))
    return _m(text)


def fit_quality(model: dict) -> str:
    f = model["fit"]
    if model["family"] == "binary":
        auc = f.get("auc", 0)
        return "strong" if auc >= 0.8 else "good" if auc >= 0.7 else "modest" if auc >= 0.6 else "weak"
    score = f.get("r2") if f.get("r2") is not None else f.get("pseudo", 0)
    if model["family"] in ("linear", "penalized"):
        return "strong" if score >= 0.6 else "good" if score >= 0.3 else "modest" if score >= 0.1 else "weak"
    return "strong" if score >= 0.2 else "good" if score >= 0.1 else "modest" if score >= 0.03 else "weak"


def verdict(model: dict) -> dict:
    f, quality = model["fit"], t(f"take.fit.{fit_quality(model)}")
    if model["family"] == "linear":
        text = t("take.overall.linear", quality=quality, y=bdi(model["y"]["name"]), pct=_pct((f.get("r2") or 0) * 100))
    elif model["family"] == "binary":
        text = t("take.overall.binary", quality=quality, acc=_pct(f["acc"] * 100), base=_pct(f["base"] * 100), auc=fmt(f["auc"], 2))
    elif model["family"] == "penalized":
        text = t("take.overall.penalized", method=method_label(model["method"]), selected=f["selected"], total=f["total"], r2=fmt(f["r2"], 2))
    else:
        text = t("take.overall.other", quality=quality, pseudo=fmt(f["pseudo"], 2))
    return {"tone": "warning" if fit_quality(model) == "weak" else "info", "text": _m(text)}


def key_stats(model: dict) -> list[dict]:
    f, method = model["fit"], model["method"]
    predictors = len({r["name"] for r in model["rows"] if r["meta"]})
    n = {"label": t("stat.n"), "value": f"{model['n']:,}", "hint": t("stat.predictors", count=predictors)}
    if method == "ols":
        return [{"label": "R²", "value": fmt(f["r2"], 3), "hint": t("stat.adjusted", value=fmt(f["adj"], 3))},
                {"label": t("stat.modelP"), "value": fmt_p(f["pF"]), "hint": f"F = {fmt(f['F'], 3)}"}, n]
    if method == "quantile":
        return [{"label": t("stat.pseudoR2"), "value": fmt(f["pseudo"], 3)}, {"label": "τ", "value": str(f["tau"])}, n]
    if method == "fe":
        return [{"label": t("stat.withinR2"), "value": fmt(f["r2"], 3)}, {"label": t("stat.entities"), "value": str(f["groups"])}, n]
    if method == "iv":
        strong = f["firstStageF"] >= 10
        return [{"label": "R²", "value": fmt(f["r2"], 3)},
                {"label": t("stat.firstStageF"), "value": fmt(f["firstStageF"], 3), "hint": t("stat.strongInstruments" if strong else "stat.weakInstruments")}, n]
    if method in ("lasso", "ridge", "enet"):
        return [{"label": "λ", "value": fmt(f["lambda"], 3)}, {"label": t("stat.cvError"), "value": fmt(f["cvMse"], 3)},
                {"label": t("stat.selected"), "value": f"{f['selected']}/{f['total']}"}]
    if method in ("logit", "probit", "cloglog"):
        auc_hint = t("stat.aucGood") if f["auc"] > 0.8 else t("stat.aucOk") if f["auc"] > 0.7 else t("stat.aucWeak")
        return [{"label": t("stat.pseudoR2"), "value": fmt(f["pseudo"], 3), "hint": f"p = {fmt_p(f['pLR'])}"},
                {"label": "AUC", "value": fmt(f["auc"], 3), "hint": auc_hint},
                {"label": t("stat.n"), "value": f"{model['n']:,}", "hint": t("stat.events", count=f["events"])}]
    if model["family"] == "linear":
        stats_ = [{"label": t("stat.pseudoR2" if method in ("gausslog", "gamma", "invgauss") else "R²"), "value": fmt(f.get("r2", 0), 3)}]
        if "groups" in f:
            stats_.append({"label": t("stat.entities"), "value": str(f["groups"])})
        if "rho" in f:
            stats_.append({"label": "ρ", "value": fmt(f["rho"], 3), "hint": t("stat.rhoHint")})
        if "order" in f:
            stats_.append({"label": t("stat.order"), "value": str(f["order"]), "hint": t("stat.orderHint")})
        if "sigma" in f:
            stats_.append({"label": "σ", "value": fmt(f["sigma"], 3), "hint": t("stat.censored", share=_pct(f["censored"] * 100))})
        return stats_ + [n]
    if method == "poisson":
        return [{"label": t("stat.pseudoR2"), "value": fmt(f["pseudo"], 3), "hint": f"p = {fmt_p(f['pLR'])}"},
                {"label": t("stat.dispersion"), "value": fmt(f["dispersion"], 3), "hint": t("stat.overdispersed" if f["dispersion"] > 1.5 else "stat.dispersionOk")}, n]
    if method in ("negbin", "zinb", "genpoisson"):
        return [{"label": t("stat.pseudoR2"), "value": fmt(f["pseudo"], 3), "hint": f"p = {fmt_p(f['pLR'])}"},
                {"label": "α", "value": fmt(f["alpha"], 3), "hint": t("stat.alphaHint")}, n]
    if model["family"] == "count":
        return [{"label": t("stat.pseudoR2"), "value": fmt(f["pseudo"], 3), "hint": f"p = {fmt_p(f['pLR'])}"}, n]
    return [{"label": t("stat.pseudoR2"), "value": fmt(f["pseudo"], 3), "hint": f"p = {fmt_p(f['pLR'])}"},
            {"label": t("stat.accuracy"), "value": _pct(f["acc"] * 100), "hint": t("stat.baseline", value=_pct(f["base"] * 100))}, n]


def information_stats(model: dict) -> list[dict]:
    f = model["fit"]
    if f.get("aic") is None:
        return []
    return [{"label": t("stat.loglik"), "value": fmt(f["logLik"], 6)},
            {"label": "AIC", "value": fmt(f["aic"], 6), "hint": t("stat.icHint")},
            {"label": "BIC", "value": fmt(f["bic"], 6), "hint": t("stat.icHint")}]


# ---------- interpretation ----------

def _dir(positive: bool, up: str, down: str) -> str:
    return t(up if positive else down)


def _term(row: dict) -> str:
    return t("int.term", name=bdi(row["name"]), dir=_dir(row["b"] > 0, "dir.positive", "dir.negative"))


def _linear(row: dict, model: dict) -> str:
    meta, y = row["meta"], bdi(model["y"]["name"])
    if meta["kind"] == "term":
        return _term(row)
    if model.get("lpm"):
        points, level = fmt(abs(row["b"]) * 100, 3), bdi(model["y"]["levels"][1])
        if meta["kind"] == "dummy":
            return t("int.lpm.dummy", ref=bdi(meta["reference"]), group=bdi(meta["level"]), y=y, level=level, points=points,
                     dir=_dir(row["b"] > 0, "word.higher", "word.lower"))
        return t("int.lpm.numeric", x=bdi(meta["source"]), y=y, level=level, points=points, dir=_dir(row["b"] > 0, "word.increases", "word.decreases"))
    size = fmt_percent(fmt(abs(math.exp(row["b"]) - 1) * 100, 3)) if model.get("log") else f"{fmt(abs(row['b']), 3)} {t('word.units')}"
    if meta["kind"] == "dummy":
        return t("int.dummy", ref=bdi(meta["reference"]), level=bdi(meta["level"]), y=y, size=size, dir=_dir(row["b"] > 0, "word.more", "word.less"))
    return t("int.numeric", x=bdi(meta["source"]), y=y, size=size, dir=_dir(row["b"] > 0, "word.increase", "word.decrease"))


def _ratio(row: dict, model: dict, key: str) -> str:
    meta = row["meta"]
    if meta["kind"] == "term":
        return _term(row)
    change = f"{fmt_percent(fmt(abs(row['ratio'] - 1) * 100, 3))} {_dir(row['ratio'] > 1, 'word.higher', 'word.lower')}"
    levels = model["y"].get("levels") or ["", ""]
    params = {"y": bdi(model["y"]["name"]), "level": bdi(meta.get("level", "")), "ref": bdi(meta.get("reference", "")),
              "x": bdi(meta["source"]), "change": change, "ratio": fmt(row["ratio"], 3), "outcomeLevel": bdi(levels[1] if len(levels) > 1 else ""),
              "group": bdi(row.get("group") or ""), "base": bdi(model.get("reference", ""))}
    return t(f"{key}.{'dummy' if meta['kind'] == 'dummy' else 'numeric'}", **params)


def interpret_row(row: dict, model: dict) -> Markup:
    method = model["method"]
    if method == "logit":
        text = _ratio(row, model, "int.logit")
    elif method == "probit":
        text = _term(row) if row["meta"]["kind"] == "term" else t(
            "int.probit", x=bdi(row["meta"]["source"]), y=bdi(model["y"]["name"]), level=bdi(model["y"]["levels"][1]),
            points=fmt(abs(row.get("effect", 0)) * 100, 3), dir=_dir(row.get("effect", 0) > 0, "word.increases", "word.decreases"))
    elif method in ("cloglog", "oprobit", "fraclogit", "beta"):
        text = _term(row)
    elif model["family"] == "count":
        text = _ratio(row, model, "int.count")
    elif method == "ologit":
        text = _ratio(row, model, "int.ordinal")
    elif method == "mlogit":
        text = _ratio(row, model, "int.mlogit")
    else:
        text = _linear(row, model)
    return _m(text)


def interpretation(model: dict) -> dict:
    predictors = [r for r in model["rows"] if r["meta"]]
    if model["family"] == "penalized":
        kept = sorted((r for r in predictors if r.get("selected")), key=lambda r: -abs(r.get("sb", 0)))
        return {"items": [_m(t("int.kept", x=bdi(r["name"]), dir=_dir(r["b"] > 0, "dir.positive", "dir.negative"))) for r in kept],
                "empty": t("int.noneKept"),
                "rest": _m(t("int.droppedList", list=Markup(", ").join(bdi(r["name"]) for r in predictors if not r.get("selected")))) if any(not r.get("selected") for r in predictors) else None}
    significant = sorted((r for r in predictors if r["p"] < 0.05), key=lambda r: -abs(r.get("sb", 0)))
    rest = list(dict.fromkeys(r["name"] for r in predictors if not r["p"] < 0.05))
    return {"items": [interpret_row(r, model) for r in significant], "empty": t("int.noneSignificant"),
            "rest": _m(t("int.notSignificantList", list=Markup(", ").join(bdi(n) for n in rest))) if rest else None}


# ---------- takeaways (level 1) ----------

def what_matters(model: dict) -> list[dict]:
    if model["family"] == "penalized":
        candidates = [r for r in model["rows"] if r["meta"] and r.get("selected")]
    else:
        candidates = [r for r in model["rows"] if r["meta"] and r["p"] < 0.05 and math.isfinite(r.get("sb", float("nan")))]
    top = sorted(candidates, key=lambda r: -abs(r["sb"]))[:3]
    peak = abs(top[0]["sb"]) if top else 1
    return [{"text": interpret_row(r, model), "up": r["b"] > 0, "width": max(6, round(abs(r["sb"]) / peak * 100)) if peak else 6} for r in top]


def translate_message(msg: dict) -> Markup:
    return _m(t(msg["key"], **msg.get("params", {})))


def watch_out(model: dict) -> list[Markup]:
    failed = [_m(t(f"check.{c['id']}.warn", value=fmt(c["value"], 3))) for c in model.get("checks", []) if c["status"] == "warn"]
    return [translate_message(w) for w in model["warnings"]] + failed


def next_steps(model: dict) -> list[dict]:
    steps = []
    bp = model["fit"].get("bp")
    if bp and bp["p"] < 0.05 and model["se_type"] == "classic":
        steps.append({"text": t("hint.robust"), "change": {"robust": True}, "label": t("reg.enable")})
    if model["method"] == "poisson" and model["fit"].get("dispersion", 0) > 1.5:
        steps.append({"text": t("hint.negbin"), "change": {"method": "negbin", "run": True}, "label": t("hint.try")})
    if model["method"] == "ols" and not model.get("log") and not model.get("lpm") and model.get("skewed"):
        steps.append({"text": t("hint.log"), "change": {"log": True}, "label": t("hint.try")})
    if fit_quality(model) == "weak":
        steps.append({"text": t("hint.weak")})
    steps.append({"text": t("hint.compare")})
    return steps[:3]


def checks(model: dict) -> list[dict]:
    return [{"status": c["status"], "text": _m(t(f"check.{c['id']}.{c['status']}", value=fmt(c["value"], 3)))} for c in model.get("checks", [])]


def stat_label(model: dict) -> str:
    return "t" if uses_t_statistic(model["method"]) else "z"
