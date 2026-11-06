"""Data access for datasets. Ownership is checked through the parent project."""

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.datasets.models import Dataset
from app.projects.models import Project


class DatasetRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_for_owner(self, dataset_id: uuid.UUID, owner_id: uuid.UUID) -> Dataset | None:
        return await self.session.scalar(
            select(Dataset).join(Project).where(Dataset.id == dataset_id, Project.owner_id == owner_id)
        )

    async def recent_for_owner(self, owner_id: uuid.UUID, limit: int = 12) -> list[Dataset]:
        rows = await self.session.scalars(
            select(Dataset).join(Project).where(Project.owner_id == owner_id).order_by(Dataset.created_at.desc()).limit(limit)
        )
        return list(rows)

    async def get_by_storage_key(self, storage_key: str) -> Dataset | None:
        return await self.session.scalar(select(Dataset).where(Dataset.storage_key == storage_key))

    async def add(self, dataset: Dataset) -> Dataset:
        self.session.add(dataset)
        await self.session.flush()
        return dataset

    async def delete(self, dataset: Dataset) -> None:
        await self.session.delete(dataset)
