"""Dataset actions: the preparation (progress) screen, type corrections, deletion and the data download."""

import io
import urllib.parse

from celery.result import AsyncResult
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import cache
from app.core.celery_app import celery
from app.core.database import get_session
from app.core.http import redirect
from app.core.i18n import current_language
from app.core.security import verify_csrf
from app.core.templates import render
from app.datasets import services
from app.datasets.dependencies import Workspace, get_dataset, get_workspace
from app.datasets.models import Dataset

router = APIRouter(prefix="/d/{dataset_id}", tags=["datasets"])
WORKSPACE_TABS = ("overview", "pair", "regression", "data")


def _overview_task_key(dataset: Dataset) -> str:
    return f"amarnama:overview-task:{dataset.id}:{dataset.version}"


@router.get("/prepare", name="prepare")
async def prepare(request: Request, ws: Workspace = Depends(get_workspace)):
    """Progress screen while the worker computes the overview; redirects to the workspace when it is ready."""
    next_tab = request.query_params.get("next", "overview")
    if ws.overview is not None:
        return redirect(request, f"/d/{ws.dataset.id}/{next_tab if next_tab in WORKSPACE_TABS else 'overview'}")
    key = _overview_task_key(ws.dataset)
    task_id = cache.get_json(key)
    failed = False
    if task_id:
        result = AsyncResult(task_id, app=celery)
        failed = result.failed()
    if not task_id or failed:
        cache.set_json(key, services.start_overview(ws.dataset, current_language.get()), ttl=3600)
    template = "partials/prepare_status.html" if request.headers.get("HX-Request") == "true" else "workspace/prepare.html"
    return render(request, template, {"dataset": ws.dataset, "project": ws.project, "next": next_tab})


@router.post("/columns/type", name="column_type", dependencies=[Depends(verify_csrf)])
async def column_type(request: Request, column: str = Form(...), forced: str = Form(...), back: str = Form("overview"),
                      dataset: Dataset = Depends(get_dataset), session: AsyncSession = Depends(get_session)):
    await services.set_column_type(session=session, dataset=dataset, column=column, forced=forced)
    return redirect(request, f"/d/{dataset.id}/prepare?{urllib.parse.urlencode({'next': back})}")


@router.post("/columns/positive", name="column_positive", dependencies=[Depends(verify_csrf)])
async def column_positive(request: Request, column: str = Form(...), level: str = Form(...), back: str = Form(""),
                          dataset: Dataset = Depends(get_dataset), session: AsyncSession = Depends(get_session)):
    await services.set_positive_level(session=session, dataset=dataset, column=column, level=level)
    return redirect(request, back or f"/d/{dataset.id}/regression")


@router.post("/delete", name="delete_dataset", dependencies=[Depends(verify_csrf)])
async def delete(dataset: Dataset = Depends(get_dataset), session: AsyncSession = Depends(get_session)):
    await services.delete_dataset(session=session, dataset=dataset)
    return RedirectResponse("/projects", status_code=303)


@router.get("/download", name="download_data")
async def download(ws: Workspace = Depends(get_workspace)):
    buffer = io.BytesIO()
    ws.data.frame.to_excel(buffer, index=False, sheet_name="Data")
    filename = urllib.parse.quote(f"{ws.dataset.name}.xlsx")
    return StreamingResponse(io.BytesIO(buffer.getvalue()), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"})
