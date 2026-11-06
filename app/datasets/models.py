import uuid

from sqlalchemy import Boolean, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base, IdMixin, TimestampMixin


class Dataset(IdMixin, TimestampMixin, Base):
    """An imported sheet. The cleaned data is a Parquet file (`storage_key`); this row holds its metadata.

    `overrides` keeps the user's corrections ({"types": {col: type}, "positive": {col: level}});
    `version` increases with every change so cached analyses are recomputed.
    """

    __tablename__ = "datasets"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255))
    original_filename: Mapped[str] = mapped_column(String(255), default="", server_default="")
    sheet_name: Mapped[str] = mapped_column(String(255), default="", server_default="")
    row_count: Mapped[int] = mapped_column(Integer)
    column_count: Mapped[int] = mapped_column(Integer)
    storage_key: Mapped[str] = mapped_column(String(64), unique=True)
    overrides: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    is_sample: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")

    project = relationship("Project", back_populates="datasets")
