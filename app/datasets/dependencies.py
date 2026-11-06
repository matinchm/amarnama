"""Loading the workspace (dataset + typed data + overview analysis) for every analysis page."""

import uuid
from dataclasses import dataclass

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.analysis.insights import cached_overview
from app.core.database import get_session
from app.core.security import current_user
from app.datasets import services
from app.datasets.loader import load_for
from app.datasets.models import Dataset
from app.datasets.typing import TypedDataset
from app.projects.models import Project
from app.users.models import User


@dataclass
class Workspace:
    user: User
    project: Project
    dataset: Dataset
    data: TypedDataset
    overview: dict | None          # None while the worker is still computing it


async def get_dataset(
    dataset_id: uuid.UUID, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)
) -> Dataset:
    return await services.get_dataset(session=session, owner=user, dataset_id=dataset_id)


async def get_workspace(
    dataset: Dataset = Depends(get_dataset), user: User = Depends(current_user), session: AsyncSession = Depends(get_session)
) -> Workspace:
    data = await run_in_threadpool(load_for, dataset)
    project = await session.get(Project, dataset.project_id)
    return Workspace(user=user, project=project, dataset=dataset, data=data, overview=cached_overview(data))
