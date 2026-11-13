"""Running models (inline for small data, in the worker for large data) and the comparison table."""

import uuid

from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core import cache
from app.core.config import settings
from app.core.exceptions import NotFoundError
from app.datasets.loader import dataset_ref, load_for
from app.datasets.models import Dataset
from app.regression.models import SavedModel
from app.regression.repository import SavedModelRepository
from app.regression.spec import ModelSpec
from app.regression.tasks import fit_and_cache, fit_model_task, model_cache_key

PENDING_TTL = 600


async def get_model(dataset: Dataset, spec: ModelSpec) -> tuple[str, dict | None]:
    """('ready', result) or ('pending', None). Large datasets are fitted by the worker; the page polls."""
    key = model_cache_key(str(dataset.id), dataset.version, spec)
    result = cache.get_json(key)
    if result is not None:
        return "ready", result
    if dataset.row_count <= settings.ASYNC_ROW_LIMIT:
        typed = await run_in_threadpool(load_for, dataset)
        return "ready", await run_in_threadpool(fit_and_cache, typed, spec)
    pending_key = f"{key}:pending"
    if cache.get_json(pending_key) is None:
        fit_model_task.delay(dataset_ref(dataset), spec.model_dump())
        cache.set_json(pending_key, True, ttl=PENDING_TTL)
    return "pending", None


def snapshot_of(result: dict, label: str, decisions: dict | None = None) -> dict:
    """Compact copy of a result for the comparison table (kept in the database)."""
    fit = result["fit"]
    rows = []
    for r in result["rows"]:
        export_name = r["name"] if r["meta"] else "_cons"
        rows.append({
            "key": f"{r['group']}: {r['name']}" if r.get("group") else r["name"],
            "export_key": f"{r['group']}: {export_name}" if r.get("group") else export_name,
            "constant": r["meta"] is None, "b": r["b"], "se": r["se"], "p": r["p"],
        })
    return {
        "label": label, "method": result["method"], "outcome": result["y"]["name"], "n": result["n"],
        "se_type": result["se_type"], "cluster": result.get("cluster"),
        "fit": {k: fit.get(k) for k in ("r2", "pseudo", "aic", "bic", "logLik")}, "rows": rows, "decisions": decisions,
    }


async def list_saved(*, session: AsyncSession, dataset: Dataset) -> list[SavedModel]:
    return await SavedModelRepository(session).list_for_dataset(dataset.id)


async def save_model(*, session: AsyncSession, dataset: Dataset, spec: ModelSpec, result: dict, decisions: dict | None = None) -> SavedModel:
    repo = SavedModelRepository(session)
    label = str(await repo.count_for_dataset(dataset.id) + 1)
    existing = {m.label for m in await repo.list_for_dataset(dataset.id)}
    while label in existing:                     # labels stay unique after deletions
        label = str(int(label) + 1)
    return await repo.add(SavedModel(
        project_id=dataset.project_id, dataset_id=dataset.id, label=label, method=result["method"],
        outcome=result["y"]["name"], spec=spec.model_fields_for_key(), snapshot=snapshot_of(result, label, decisions),
    ))


async def delete_saved(*, session: AsyncSession, dataset: Dataset, model_id: uuid.UUID) -> None:
    repo = SavedModelRepository(session)
    saved = await repo.get(model_id, dataset.id)
    if saved is None:
        raise NotFoundError()
    await repo.delete(saved)
