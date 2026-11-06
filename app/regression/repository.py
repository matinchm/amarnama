"""Data access for saved (compared) models."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.regression.models import SavedModel


class SavedModelRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_for_dataset(self, dataset_id: uuid.UUID) -> list[SavedModel]:
        rows = await self.session.scalars(select(SavedModel).where(SavedModel.dataset_id == dataset_id).order_by(SavedModel.created_at))
        return list(rows)

    async def count_for_dataset(self, dataset_id: uuid.UUID) -> int:
        return int(await self.session.scalar(select(func.count(SavedModel.id)).where(SavedModel.dataset_id == dataset_id)) or 0)

    async def get(self, model_id: uuid.UUID, dataset_id: uuid.UUID) -> SavedModel | None:
        return await self.session.scalar(select(SavedModel).where(SavedModel.id == model_id, SavedModel.dataset_id == dataset_id))

    async def add(self, saved: SavedModel) -> SavedModel:
        self.session.add(saved)
        await self.session.flush()
        return saved

    async def delete(self, saved: SavedModel) -> None:
        await self.session.delete(saved)
