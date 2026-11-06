"""Guest mode housekeeping: guests are temporary, so their data is deleted when they leave or go idle."""

import asyncio
import logging
import time
from datetime import timedelta

from sqlalchemy import delete, select

from app.core.config import settings
from app.core.database import SessionFactory, utcnow
from app.core.security import GUEST_PREFIX
from app.core.storage import dataset_path, uploads_dir
from app.datasets.models import Dataset
from app.projects.models import Project
from app.users.models import User

log = logging.getLogger("amarnama.guests")


async def erase_users(session, user_ids: list) -> int:
    """Delete users with everything they own: dataset files first, then the rows (the database cascades)."""
    if not user_ids:
        return 0
    keys = (await session.scalars(
        select(Dataset.storage_key).join(Project, Dataset.project_id == Project.id).where(Project.owner_id.in_(user_ids))
    )).all()
    for key in keys:
        dataset_path(key).unlink(missing_ok=True)
    await session.execute(delete(User).where(User.id.in_(user_ids)))
    return len(user_ids)


def _sweep_uploads(max_age_minutes: int = 60) -> None:
    """Raw uploads are removed after parsing; this catches the ones whose import never finished."""
    cutoff = time.time() - max_age_minutes * 60
    for path in uploads_dir().iterdir():
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        except OSError:
            pass


async def purge_idle_guests() -> int:
    cutoff = utcnow() - timedelta(minutes=settings.GUEST_TTL_MINUTES)
    async with SessionFactory() as session:
        ids = (await session.scalars(
            select(User.id).where(User.username.like(f"{GUEST_PREFIX}%"), User.updated_at < cutoff)
        )).all()
        count = await erase_users(session, list(ids))
        await session.commit()
    _sweep_uploads()
    return count


async def purge_loop() -> None:
    while True:
        try:
            removed = await purge_idle_guests()
            if removed:
                log.info("removed %s idle guest(s)", removed)
        except Exception:                               # never let housekeeping stop the app
            log.exception("guest cleanup failed")
        await asyncio.sleep(settings.GUEST_CLEANUP_MINUTES * 60)
