"""Data access for projects (always scoped to their owner)."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.datasets.models import Dataset
from app.projects.models import Project


class ProjectRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_for_owner(self, owner_id: uuid.UUID) -> list[tuple[Project, int]]:
        """Projects of a user, newest first, with their dataset count."""
        counts = (
            select(Dataset.project_id, func.count(Dataset.id).label("n"))
            .group_by(Dataset.project_id)
            .subquery()
        )
        rows = await self.session.execute(
            select(Project, func.coalesce(counts.c.n, 0))
            .outerjoin(counts, counts.c.project_id == Project.id)
            .where(Project.owner_id == owner_id)
            .order_by(Project.updated_at.desc())
        )
        return [(project, int(n)) for project, n in rows.all()]

    async def get_for_owner(self, project_id: uuid.UUID, owner_id: uuid.UUID) -> Project | None:
        return await self.session.scalar(
            select(Project)
            .where(Project.id == project_id, Project.owner_id == owner_id)
            .options(selectinload(Project.datasets))
        )

    async def add(self, project: Project) -> Project:
        self.session.add(project)
        await self.session.flush()
        return project

    async def delete(self, project: Project) -> None:
        await self.session.delete(project)
