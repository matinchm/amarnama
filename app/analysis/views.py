"""Workspace pages: overview, relationships (two variables), data, and the Variables sidebar."""

import math

import pandas as pd
from fastapi import APIRouter, Depends, Request
from fastapi.responses import RedirectResponse
from starlette.concurrency import run_in_threadpool

from app.analysis.context import workspace
from app.analysis.descriptives import descriptive_rows
from app.analysis.pairs import analyze_pair, strength_key
from app.charts.charts import box_plot, histogram, scatter_plot, stacked_bars
from app.core.templates import render
from app.datasets.dependencies import Workspace, get_workspace

router = APIRouter(prefix="/d/{dataset_id}", tags=["workspace"])
PREVIEW_ROWS = 100


def _needs_preparation(ws: Workspace):
    """The overview is computed before any workspace page is shown (progress screen until ready)."""
    return None if ws.overview is not None else RedirectResponse(f"/d/{ws.dataset.id}/prepare", status_code=303)


@router.get("", name="workspace")
async def workspace_home(ws: Workspace = Depends(get_workspace)):
    return RedirectResponse(f"/d/{ws.dataset.id}/overview", status_code=303)


@router.get("/overview", name="overview")
async def overview(request: Request, ws: Workspace = Depends(get_workspace)):
    if redirect := _needs_preparation(ws):
        return redirect
    rows = descriptive_rows(ws.data)
    total_cells = ws.data.row_count * len(ws.data.columns)
    missing = sum(c.n_missing for c in ws.data.columns)
    mini_charts = {c.name: histogram(ws.data.numeric[c.name], mini=True) for c in ws.data.columns if c.type == "numeric"}
    context = workspace(ws, "overview", request.query_params.get("var")) | {
        "overview": ws.overview, "descriptives": rows, "mini_charts": mini_charts,
        "completeness": round(100 * (total_cells - missing) / total_cells) if total_cells else 0, "missing_cells": missing,
        "usable_count": len(ws.data.usable_columns()), "export_open": request.query_params.get("export") == "descriptives",
        "export_format": request.query_params.get("fmt", "xlsx"), "show_workflow": ws.data.is_sample and not request.cookies.get("hide_workflow"),
        "strength_key": strength_key,
    }
    return render(request, "workspace/overview.html", context)


@router.get("/pair", name="pair")
async def pair(request: Request, ws: Workspace = Depends(get_workspace)):
    if redirect := _needs_preparation(ws):
        return redirect
    usable = ws.data.usable_columns()
    context = workspace(ws, "pair") | {"usable": usable, "overview": ws.overview, "strength_key": strength_key}
    if len(usable) >= 2:
        a = ws.data.column(request.query_params.get("a")) or usable[0]
        b = ws.data.column(request.query_params.get("b")) or next(c for c in usable if c.name != a.name)
        context |= {"a": a, "b": b}
        if a.name != b.name and a.usable and b.usable:
            result = await run_in_threadpool(analyze_pair, ws.data, a, b)
            context |= {"result": result, "chart": _pair_chart(result, a, b)}
    template = "partials/pair_main.html" if request.headers.get("HX-Request") == "true" else "workspace/pair.html"
    return render(request, template, context)


def _pair_chart(result: dict, a, b):
    if result["kind"] == "corr":
        return scatter_plot(result["xs"], result["ys"], x_label=a.name, y_label=b.name, fit=(result["slope"], result["intercept"]))
    if result["kind"] == "group":
        return box_plot(result["groups"], result["num"])
    if result["kind"] == "chi":
        return stacked_bars(result)
    return ""


def _search(frame, query: str):
    """First PREVIEW_ROWS rows containing `query` in any cell. Scans in chunks and stops once the page is full."""
    if not query:
        return frame.head(PREVIEW_ROWS)
    found = []
    for start in range(0, len(frame), 20_000):
        chunk = frame.iloc[start:start + 20_000]
        mask = chunk.astype(str).apply(lambda col: col.str.lower().str.contains(query, regex=False, na=False)).any(axis=1)
        found.append(chunk[mask])
        if sum(len(f) for f in found) >= PREVIEW_ROWS:
            break
    return pd.concat(found).head(PREVIEW_ROWS) if found else frame.head(0)


@router.get("/data", name="data")
async def data(request: Request, ws: Workspace = Depends(get_workspace)):
    if redirect := _needs_preparation(ws):
        return redirect
    query = request.query_params.get("q", "").strip().lower()
    preview = await run_in_threadpool(_search, ws.data.frame, query)
    rows = [[None if (isinstance(v, float) and math.isnan(v)) else v for v in row] for row in preview.itertuples(index=False)]
    context = workspace(ws, "data") | {"rows": rows, "columns": list(ws.data.frame.columns), "query": request.query_params.get("q", ""),
                                       "shown": len(rows), "total": ws.data.row_count}
    template = "partials/data_table.html" if request.headers.get("HX-Request") == "true" and request.headers.get("HX-Target") == "data-table" else "workspace/data.html"
    return render(request, template, context)


@router.get("/variables", name="variables")
async def variables(request: Request, ws: Workspace = Depends(get_workspace)):
    """The sidebar alone (HTMX), with another variable selected."""
    return render(request, "partials/sidebar.html", workspace(ws, request.query_params.get("tab", "overview"), request.query_params.get("var")))
