"""Downloads and copy-ready previews of every table, and the full HTML report."""

import datetime
import re
import urllib.parse

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from app.analysis.descriptives import descriptive_rows
from app.core.database import get_session
from app.core.exceptions import NotFoundError
from app.core.i18n import direction
from app.core.templates import render, templates
from app.datasets.dependencies import Workspace, get_workspace
from app.exports.script import SUPPORTED, build_bundle
from app.exports.specs import coefficient_spec, comparison_spec, descriptives_spec, joint_tests_spec
from app.exports.tables import FORMATS, html_table, render_file, render_text
from app.regression import decisions as decision_log, presenter, services
from app.regression.engine import fit_model
from app.regression.views import spec_from

router = APIRouter(prefix="/d/{dataset_id}", tags=["exports"])
KINDS = ("coefficients", "comparison", "descriptives", "joint")


def _safe_name(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", text.strip())[:60] or "export"


async def _spec_for(kind: str, request: Request, ws: Workspace, session: AsyncSession) -> tuple[dict, str]:
    """(table spec, base file name) for an export kind."""
    if kind == "descriptives":
        return descriptives_spec(descriptive_rows(ws.data), ws.dataset.name), f"descriptives_{ws.dataset.name}"
    if kind == "comparison":
        saved = await services.list_saved(session=session, dataset=ws.dataset)
        if not saved:
            raise NotFoundError()
        return comparison_spec([s.snapshot for s in saved]), "model_comparison"
    spec = spec_from(request.query_params)
    status, model = await services.get_model(ws.dataset, spec)
    if status != "ready" or not model or "error" in model:
        raise NotFoundError()
    if kind == "joint":
        return joint_tests_spec(model), f"joint_tests_{model['y']['name']}"
    return coefficient_spec(model), f"{model['y']['name']}_{model['method']}"


@router.get("/export/{kind}", name="export")
async def export(request: Request, kind: str, ws: Workspace = Depends(get_workspace), session: AsyncSession = Depends(get_session)):
    """?fmt=xlsx|csv|latex|markdown|text; &download=1 for the file, otherwise the preview panel (HTMX)."""
    fmt = request.query_params.get("fmt", "xlsx")
    if kind not in KINDS or fmt not in FORMATS:
        raise NotFoundError()
    spec, base = await _spec_for(kind, request, ws, session)
    if request.query_params.get("download"):
        content, extension, media_type = render_file(spec, fmt)
        filename = urllib.parse.quote(f"{_safe_name(base)}.{extension}")
        return Response(content, media_type=media_type, headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"})
    query = urllib.parse.urlencode([(k, v) for k, v in request.query_params.multi_items() if k not in ("fmt", "download")])
    return render(request, "partials/export_panel.html", {
        "kind": kind, "fmt": fmt, "formats": FORMATS, "text": render_text(spec, fmt), "dataset": ws.dataset, "query": query,
    })


@router.get("/report", name="report")
async def report(request: Request, ws: Workspace = Depends(get_workspace), session: AsyncSession = Depends(get_session)):
    """Standalone HTML report (opens in a browser and in Word). Prose in the UI language, tables in English."""
    spec = spec_from(request.query_params)
    status, model = await services.get_model(ws.dataset, spec)
    if status != "ready" or not model or "error" in model:
        raise NotFoundError()
    saved = await services.list_saved(session=session, dataset=ws.dataset)
    log = await run_in_threadpool(decision_log.collect, ws.data, spec, model)
    html = templates.get_template("report/report.html").render(
        decisions=log,
        dir=direction(), dataset=ws.dataset, model=model, summary=presenter.model_summary(model),
        interpretation=presenter.interpretation(model), checks=presenter.checks(model), watch=presenter.watch_out(model),
        se_description=presenter.se_description(model), method_label=presenter.method_label(model["method"]),
        coefficients=html_table(coefficient_spec(model)),
        joint=html_table(joint_tests_spec(model)) if model.get("joint_tests") else "",
        comparison=html_table(comparison_spec([s.snapshot for s in saved])) if saved else "",
        generated=datetime.date.today().isoformat(),
    )
    filename = urllib.parse.quote(f"{_safe_name('report_' + model['y']['name'] + '_' + model['method'])}.html")
    return Response(html, media_type="text/html; charset=utf-8", headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"})


@router.get("/reproduce", name="reproduce")
async def reproduce(request: Request, ws: Workspace = Depends(get_workspace)):
    """Zip with the exact analysis data and a standalone script that reproduces the coefficient table."""
    spec = spec_from(request.query_params)
    keep: dict = {}
    model = await run_in_threadpool(fit_model, ws.data, spec, keep)
    if "error" in model or keep.get("method") not in SUPPORTED:
        raise NotFoundError()
    bundle = await run_in_threadpool(build_bundle, keep, spec, model, ws.dataset.name)
    filename = urllib.parse.quote(f"{_safe_name('reproduce_' + model['y']['name'] + '_' + model['method'])}.zip")
    return Response(bundle, media_type="application/zip", headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"})
