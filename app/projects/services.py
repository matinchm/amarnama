"""Project rules: every project belongs to one user and is only visible to them."""

import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.datasets import services as dataset_services
from app.datasets.models import Dataset
from app.projects.models import Project
from app.projects.repository import ProjectRepository
from app.projects.schemas import ProjectForm
from app.users.models import User


async def list_projects(*, session: AsyncSession, owner: User) -> list[tuple[Project, int]]:
    return await ProjectRepository(session).list_for_owner(owner.id)


async def get_project(*, session: AsyncSession, owner: User, project_id: uuid.UUID) -> Project:
    project = await ProjectRepository(session).get_for_owner(project_id, owner.id)
    if project is None:
        raise NotFoundError("projects.notFound")
    return project


async def create_project(*, session: AsyncSession, owner: User, form: ProjectForm) -> Project:
    return await ProjectRepository(session).add(Project(owner_id=owner.id, name=form.name, description=form.description))


async def create_sample_project(*, session: AsyncSession, owner: User, language: str, name: str) -> tuple[Project, Dataset]:
    """A project with the built-in example dataset, so a new user can try every feature at once."""
    project = await ProjectRepository(session).add(Project(owner_id=owner.id, name=name, description=""))
    dataset = await dataset_services.create_sample_dataset(session=session, project=project, language=language)
    return project, dataset


async def delete_project(*, session: AsyncSession, owner: User, project_id: uuid.UUID) -> None:
    project = await get_project(session=session, owner=owner, project_id=project_id)
    for dataset in project.datasets:
        dataset_services.remove_dataset_file(dataset)
    await ProjectRepository(session).delete(project)
