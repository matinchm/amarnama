"""Post-estimation panel: coefficient tests and predictions for the fitted model (HTMX)."""

import numpy as np
from fastapi import APIRouter, Depends, Request

from app.core.templates import render
from app.datasets.dependencies import Workspace, get_workspace
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_session
from app.regression import compare as compare_models
from app.regression import postestimation as post
from app.regression import presenter, services
from app.regression.views import spec_from

router = APIRouter(prefix="/d/{dataset_id}/regression", tags=["post-estimation"])


def _sources(model: dict, ws: Workspace) -> list[dict]:
    """Variables the user can set for a prediction, with a default value (mean, or the reference level)."""
    seen: dict[str, dict] = {}
    for row in model["rows"]:
        meta = row["meta"]
        if not meta or row.get("group"):
            continue
        names = [meta["source"]]
        if " × " in row["name"]:
            names = row["name"].split(" × ")
        for name in names:
            if name in seen:
                continue
            column = ws.data.column(name)
            if column is None:
                continue
            if meta["kind"] == "dummy" and name == meta["source"]:
                seen[name] = {"name": name, "kind": "categorical", "levels": column.levels, "default": column.levels[0]}
            else:
                values = ws.data.numeric.get(name)
                mean = float(np.nanmean(values)) if values is not None and np.isfinite(values).any() else 0.0
                seen[name] = {"name": name, "kind": "numeric", "default": round(mean, 4)}
    return list(seen.values())


@router.get("/post", name="post_estimation")
async def post_estimation(request: Request, ws: Workspace = Depends(get_workspace)):
    spec = spec_from(request.query_params)
    status, model = await services.get_model(ws.dataset, spec)
    context = {"dataset": ws.dataset, "spec": spec, "query": spec.query(run=True), "ready": False}
    if status != "ready" or not model or "error" in model or not model.get("cov"):
        return render(request, "partials/post_panel.html", context)
    params = request.query_params
    context |= {"ready": True, "names": post.coefficient_names(model), "sources": _sources(model, ws), "selected": params.getlist("pc"),
                "mode": params.get("pm", "zero"), "constant": params.get("pk", "0"), "values": {}, "model": model}
    try:
        if params.getlist("pc"):
            context["wald"] = post.wald(model, params.getlist("pc"), context["mode"], float(params.get("pk", "0") or 0))
    except post.PostError as error:
        context["wald_error"] = presenter.translate_message({"key": error.key, "params": error.params})
    except ValueError:
        context["wald_error"] = presenter.translate_message({"key": "post.pickCoefficients", "params": {}})
    if params.get("predict"):
        values = {}
        for source in context["sources"]:
            raw = params.get(f"pv_{source['name']}", str(source["default"]))
            values[source["name"]] = raw
        context["values"] = values
        try:
            numeric = {k: (float(v) if next(s for s in context["sources"] if s["name"] == k)["kind"] == "numeric" else v) for k, v in values.items()}
            context["prediction"] = post.predict(model, numeric)
        except post.PostError as error:
            context["predict_error"] = presenter.translate_message({"key": error.key, "params": error.params})
        except ValueError:
            context["predict_error"] = presenter.translate_message({"key": "post.badNumber", "params": {}})
    return render(request, "partials/post_panel.html", context)


@router.get("/compare", name="compare_models")
async def compare(request: Request, ws: Workspace = Depends(get_workspace), session: AsyncSession = Depends(get_session)):
    """Likelihood-ratio test and information criteria for two saved models (HTMX)."""
    labels = [request.query_params.get("a", ""), request.query_params.get("b", "")]
    saved = {s.label: s.snapshot for s in await services.list_saved(session=session, dataset=ws.dataset)}
    context: dict = {"dataset": ws.dataset}
    if labels[0] == labels[1] or any(label not in saved for label in labels):
        context["error"] = presenter.translate_message({"key": "cmp.pickTwo", "params": {}})
    else:
        try:
            context["result"] = compare_models.compare(saved[labels[0]], saved[labels[1]])
        except post.PostError as error:
            context["error"] = presenter.translate_message({"key": error.key, "params": error.params})
    return render(request, "partials/compare_result.html", context)
