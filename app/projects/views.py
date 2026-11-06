"""Projects dashboard, project page (datasets + upload) and project actions."""

import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import cache
from app.core.database import get_session
from app.core.exceptions import AppError
from app.core.http import redirect
from app.core.i18n import current_language, t
from app.core.security import current_user, verify_csrf
from app.core.templates import render
from app.datasets import services as dataset_services
from app.projects import services
from app.projects.schemas import ProjectForm
from app.users.models import User

router = APIRouter(prefix="/projects", tags=["projects"])
UPLOAD_TTL = 3600


@router.get("", name="projects")
async def dashboard(request: Request, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    datasets = await dataset_services.recent_datasets(session=session, owner=user)
    return render(request, "projects/list.html", {"datasets": datasets})


@router.post("/sample", name="create_sample_project", dependencies=[Depends(verify_csrf)])
async def create_sample(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    _, dataset = await services.create_sample_project(session=session, owner=user, language=current_language.get(), name=t("projects.sampleName"))
    return RedirectResponse(f"/d/{dataset.id}/prepare", status_code=303)


@router.get("/{project_id}", name="project", include_in_schema=False)
async def project_page(project_id: uuid.UUID):
    return RedirectResponse("/projects", status_code=303)       # projects are an implementation detail now


# ---------- uploads (parsed by the worker; the page polls) ----------

@router.post("/upload", name="quick_upload", dependencies=[Depends(verify_csrf)])
async def quick_upload(request: Request, file: UploadFile = File(...),
                       user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    """The one-step start: the file is the whole form; the project that holds it is created behind the scenes."""
    stem = Path(file.filename or "").stem.strip() or t("projects.untitled")
    project = await services.create_project(session=session, owner=user, form=ProjectForm(name=stem))
    return await _begin_import(request, project, file)


@router.post("/{project_id}/upload", name="upload", dependencies=[Depends(verify_csrf)])
async def upload(request: Request, project_id: uuid.UUID, file: UploadFile = File(...),
                 user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    project = await services.get_project(session=session, owner=user, project_id=project_id)
    return await _begin_import(request, project, file)


async def _begin_import(request: Request, project, file: UploadFile):
    try:
        path = await dataset_services.save_upload(file)
    except AppError as error:
        return render(request, "partials/import_status.html", {"project": project, "error": error.message_key, "params": error.params})
    task_id = dataset_services.start_import(path=path, sheet=None, language=current_language.get())
    cache.set_json(f"amarnama:upload:{task_id}", {"path": str(path), "filename": file.filename or "data", "project": str(project.id)}, ttl=UPLOAD_TTL)
    return render(request, "partials/import_status.html", {"project": project, "task_id": task_id, "stage": "reading"})


@router.get("/{project_id}/imports/{task_id}", name="import_status")
async def import_status(request: Request, project_id: uuid.UUID, task_id: str,
                        user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    project = await services.get_project(session=session, owner=user, project_id=project_id)
    upload = cache.get_json(f"amarnama:upload:{task_id}")
    if not upload or upload["project"] != str(project.id):
        return render(request, "partials/import_status.html", {"project": project, "error": "app.readError"})
    state, result = dataset_services.import_status(task_id)
    if state == "pending":
        return render(request, "partials/import_status.html", {"project": project, "task_id": task_id, "stage": "reading"})
    if "error" in result:
        return render(request, "partials/import_status.html", {"project": project, "error": result["error"]})
    if "sheets" in result:
        return render(request, "partials/import_status.html", {"project": project, "task_id": task_id, "sheets": result["sheets"]})
    dataset = await dataset_services.finish_import(session=session, project=project, meta=result, filename=upload["filename"])
    await session.flush()
    return redirect(request, f"/d/{dataset.id}/prepare")


@router.post("/{project_id}/imports/{task_id}/sheet", name="import_sheet", dependencies=[Depends(verify_csrf)])
async def choose_sheet(request: Request, project_id: uuid.UUID, task_id: str, sheet: str = Form(...),
                       user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    project = await services.get_project(session=session, owner=user, project_id=project_id)
    upload = cache.get_json(f"amarnama:upload:{task_id}")
    if not upload or upload["project"] != str(project.id):
        return render(request, "partials/import_status.html", {"project": project, "error": "app.readError"})
    new_task = dataset_services.start_import(path=Path(upload["path"]), sheet=sheet, language=current_language.get())
    cache.set_json(f"amarnama:upload:{new_task}", upload, ttl=UPLOAD_TTL)
    return render(request, "partials/import_status.html", {"project": project, "task_id": new_task, "stage": "building"})
