"""Regression workbench: outcome chooser, model form, results (polled while the worker fits), comparison."""

import uuid

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.analysis.context import workspace
from app.analysis.insights import rank_predictors
from app.analysis.pairs import is_informative, analyze_pair
from app.charts.charts import forest_plot, histogram, roc_chart, scatter_plot
from app.core.database import get_session
from app.core.http import redirect
from app.core.i18n import t
from app.core.security import verify_csrf
from app.core import cache
from app.core.templates import render
from app.datasets.loader import dataset_ref
from app.datasets.timeaxis import is_time_like
from app.datasets.dependencies import Workspace, get_workspace
from app.datasets.typing import TypedDataset
from app.exports.script import SUPPORTED as SCRIPT_METHODS
from app.regression import advisor, decisions as decision_log, presenter, services
from app.regression.engine import resolve_method
from app.regression.methods import (AUTO_RUN_METHODS, CLUSTER_METHODS, ENTITY_METHODS, GROUP_ORDER, IV_METHODS, LOG_METHODS, METHODS, ROBUST_METHODS,
                                    TIME_SERIES_METHODS, WEIGHT_METHODS, default_method)
from app.regression.spec import TAUS, ModelSpec
from app.regression.tasks import boot_cache_key, bootstrap_workflow_task
from app.regression.workflow_boot import DEFAULT_B

router = APIRouter(prefix="/d/{dataset_id}/regression", tags=["regression"])


def spec_from(params) -> ModelSpec:
    """ModelSpec from query parameters or form data (multi-valued fields use getlist)."""
    data = {key: params.get(key) for key in ("y", "method", "tau", "entity", "time", "weight", "cluster", "ia", "ib", "q", "ar", "ma", "diff", "lags")}
    for key in ("x", "endog", "inst", "sq"):
        data[key] = params.getlist(key)
    for key in ("log", "run"):
        data[key] = params.get(key) in ("1", "on", "true")
    data["robust"] = True if params.get("robust") in ("1", "on", "true") else False if params.get("robust") in ("0", "false") else None
    return ModelSpec(**{k: v for k, v in data.items() if v is not None})


def _outcome_candidates(data: TypedDataset) -> list[dict]:
    """Likely outcomes first: numeric, then binary, ordinal, categorical; later columns first within a type."""
    order = {"numeric": 0, "binary": 1, "ordinal": 2, "categorical": 3}
    indexed = list(enumerate(data.usable_columns()))
    indexed.sort(key=lambda item: (order[item[1].type], -item[0]))
    return [{"column": c, "method": presenter.method_label(default_method(c))} for _, c in indexed]


def presenter_test_name(test_id: str) -> str:
    return t(f"tst.{test_id}.name")


def _controls(ws: Workspace, spec: ModelSpec, method: str) -> dict:
    data = ws.data
    outcome = data.column(spec.y)
    usable = data.usable_columns()
    informative = {c.name for c in usable if c.name != outcome.name and is_informative(analyze_pair(data, outcome, c))}
    predictors = sorted((c for c in usable if c.name != outcome.name), key=lambda c: c.name not in informative)
    selected = [data.column(n) for n in spec.x if data.column(n)]
    group_columns = [c for c in data.columns if c.name != outcome.name and c.type not in ("empty", "constant")]
    recommended = advisor.recommend(data, outcome, spec) if spec.y else []
    advice_summary = advisor.summary(data, outcome, spec) if spec.y else {"count": 0, "flagged": []}
    advice_summary = {"count": advice_summary["count"], "flagged": [presenter_test_name(i) for i in advice_summary["flagged"]]}
    recommended_ids = {r["id"] for r in recommended}
    for item in recommended:
        item["label"] = presenter.method_label(item["id"])
        item["text"] = t(item["reason"]["key"], **item["reason"]["params"])
    method_groups = []
    for group in GROUP_ORDER:
        entries = [{"id": m.id, "label": presenter.method_label(m.id), "natural": m.applies(data, outcome)}
                   for m in METHODS.values() if m.group == group and m.id not in recommended_ids]
        if entries:
            method_groups.append({"id": group, "methods": entries})
    return {
        "outcome": outcome, "method": method, "usable": usable, "predictors": predictors, "informative": informative,
        "recommended": recommended, "advice_summary": advice_summary, "method_groups": method_groups, "natural_method": METHODS[method].applies(data, outcome),
        "entity_method": method in ENTITY_METHODS, "iv_method": method in IV_METHODS, "ts_method": method in TIME_SERIES_METHODS, "log_allowed": method in LOG_METHODS,
        "rationale": presenter.method_rationale(method, outcome),
        "family": METHODS[method].family, "lpm": method == "ols" and outcome.type == "binary",
        "robust_allowed": method in ROBUST_METHODS, "cluster_allowed": method in CLUSTER_METHODS,
        "numeric_selected": [c for c in selected if c.type in ("numeric", "ordinal")],
        "interaction_columns": [c for c in selected if c.type != "categorical"],
        "instrument_candidates": [c for c in usable if c.name != outcome.name and c.name not in spec.x],
        "group_columns": group_columns, "taus": TAUS,
        "time_columns": [c for c in data.columns if is_time_like(c) and c.name != outcome.name],
        "weight_columns": [c for c in data.columns if c.type == "numeric" and c.name != outcome.name], "weight_allowed": method in WEIGHT_METHODS,
        "suggestions": (ws.overview or {}).get("suggestions", [])[:3],
    }


def _results_view(model: dict) -> dict:
    """Everything the results templates need, with texts in the request language."""
    effects = [{"label": f"{r['group']}: {r['name']}" if r.get("group") else r["name"], "estimate": r["sb"], "lo": r["slo"], "hi": r["shi"], "p": r["p"]}
               for r in model["rows"] if r["meta"] and r.get("sb") is not None]
    plot = model.get("plot")
    diagnostics = {}
    if plot:
        diagnostics = {
            "actual": scatter_plot(plot["fitted"], plot["actual"], x_label=t("diag.fitted"), y_label=t("diag.actual"), diagonal=True),
            "residuals": scatter_plot(plot["fitted"], plot["resid"], x_label=t("diag.fitted"), y_label=t("diag.residual"), zero_line=True),
            "distribution": histogram(plot["resid"], t("diag.residual")),
        }
    return {
        "model": model, "verdict": presenter.verdict(model), "summary": presenter.model_summary(model),
        "stat_label": presenter.stat_label(model), "se_description": presenter.se_description(model),
        "key_stats": presenter.key_stats(model) + presenter.information_stats(model),
        "matters": presenter.what_matters(model), "watch": presenter.watch_out(model), "steps": presenter.next_steps(model),
        "interpretation": presenter.interpretation(model), "checks": presenter.checks(model),
        "forest": forest_plot(effects, "β" if model["family"] in ("linear", "penalized") else t("chart.stdEffect")),
        "roc": roc_chart(model["roc"]) if model.get("roc") else "", "diagnostics": diagnostics,
        "script_ok": model["method"] in SCRIPT_METHODS, "has_ratio": bool(model.get("ratio_label")), "has_effect": any("effect" in r for r in model["rows"]),
    }


@router.get("", name="regression")
async def regression(request: Request, ws: Workspace = Depends(get_workspace), session: AsyncSession = Depends(get_session)):
    if ws.overview is None:
        return redirect(request, f"/d/{ws.dataset.id}/prepare?next=regression")
    spec = spec_from(request.query_params)
    data = ws.data
    context = workspace(ws, "regression")
    saved = await services.list_saved(session=session, dataset=ws.dataset)
    context["saved"] = [s.snapshot | {"id": str(s.id)} for s in saved]

    method = resolve_method(data, spec)
    if method is None:                                       # step 1: choose what to explain
        context |= {"candidates": _outcome_candidates(data), "spec": spec}
        return render(request, _template(request, "chooser"), context)

    if request.query_params.get("choose") and not spec.x:   # chosen from the cards: start with the ★ predictors
        spec = spec.model_copy(update={"x": await run_in_threadpool(rank_predictors, data, data.column(spec.y), 6)})
    spec = spec.model_copy(update={"method": method})
    context |= {"spec": spec, **await run_in_threadpool(_controls, ws, spec, method)}

    may_run = bool(spec.x) and (method in AUTO_RUN_METHODS or spec.run)
    if may_run:
        status, model = await services.get_model(ws.dataset, spec)
        context["status"] = status
        if model is not None and "error" not in model:
            context |= _results_view(model)
        elif model is not None:
            context["error"] = presenter.translate_message(model["error"])
    else:
        context["status"] = "idle"
    context["export_open"] = request.query_params.get("export")
    context["export_format"] = request.query_params.get("fmt", "xlsx")
    return render(request, _template(request, "main"), context)


def _template(request: Request, part: str) -> str:
    """Full page, or only the workspace area for HTMX requests."""
    if request.headers.get("HX-Request") != "true":
        return "workspace/regression.html"
    if request.headers.get("HX-Target") == "results-pane":
        return "partials/regression_results.html"
    return "partials/regression_chooser.html" if part == "chooser" else "partials/regression_main.html"


@router.post("/save", name="save_model", dependencies=[Depends(verify_csrf)])
async def save(request: Request, ws: Workspace = Depends(get_workspace), session: AsyncSession = Depends(get_session)):
    form = await request.form()
    spec = spec_from(form)
    status, model = await services.get_model(ws.dataset, spec)
    if status == "ready" and model and "error" not in model:
        log = await run_in_threadpool(decision_log.collect, ws.data, spec, model)
        await services.save_model(session=session, dataset=ws.dataset, spec=spec, result=model, decisions=log)
    return redirect(request, f"/d/{ws.dataset.id}/regression?{spec.query(run=True)}#comparison")


@router.post("/saved/{model_id}/delete", name="delete_saved_model", dependencies=[Depends(verify_csrf)])
async def delete_saved(request: Request, model_id: uuid.UUID, ws: Workspace = Depends(get_workspace), session: AsyncSession = Depends(get_session)):
    form = await request.form()
    await services.delete_saved(session=session, dataset=ws.dataset, model_id=model_id)
    return redirect(request, f"/d/{ws.dataset.id}/regression?{form.get('back', '')}")


@router.get("/honest", name="honest_intervals")
async def honest_intervals(request: Request, ws: Workspace = Depends(get_workspace)):
    """Bootstrap of the whole decision workflow, computed in the worker (HTMX; polls until it is ready)."""
    spec = spec_from(request.query_params)
    try:
        boots = max(19, min(499, int(request.query_params.get("b", DEFAULT_B))))
    except ValueError:
        boots = DEFAULT_B
    key = boot_cache_key(str(ws.dataset.id), ws.dataset.version, spec, boots)
    result = cache.get_json(key)
    pending_key = f"{key}:pending"
    if result is None and cache.get_json(pending_key) is None:
        bootstrap_workflow_task.delay(dataset_ref(ws.dataset), spec.model_dump(), boots)
        cache.set_json(pending_key, True, ttl=1800)
    context = {"dataset": ws.dataset, "spec": spec, "boots": boots, "result": result, "query": spec.query(run=True)}
    if result and "error" in result:
        context["error"] = presenter.translate_message(result["error"])
    return render(request, "partials/honest.html", context)
