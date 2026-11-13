"""The Tests tab: pick the variables once, run any test on demand, read what it means for the choice of model."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import RedirectResponse
from starlette.concurrency import run_in_threadpool

from app.analysis.context import workspace
from app.core.templates import render
from app.datasets.timeaxis import is_time_like
from app.datasets.dependencies import Workspace, get_workspace
from app.hypothesis import runner
from app.hypothesis.catalog import BY_ID, GROUPS, SPEC, TESTS
from app.regression.spec import ModelSpec
from app.regression.views import spec_from

router = APIRouter(prefix="/d/{dataset_id}/tests", tags=["tests"])


def _setup_query(spec: ModelSpec, var: str | None, **changes) -> str:
    """Query string for the current selection (used by every link on the page)."""
    from urllib.parse import urlencode

    pairs: list[tuple[str, str]] = []
    data = {"y": spec.y, "x": spec.x, "entity": spec.entity, "time": spec.time, "endog": spec.endog, "inst": spec.inst, "v": var, **changes}
    for key, value in data.items():
        if value in (None, "", []):
            continue
        pairs.extend((key, v) for v in value) if isinstance(value, list) else pairs.append((key, str(value)))
    return urlencode(pairs)


def _cards(ws: Workspace, spec: ModelSpec, var: str | None, results: dict[str, dict] | None = None) -> list[dict]:
    """The catalogue in display order, each test with its readiness and (if known) its latest result."""
    cards = []
    for test in TESTS:
        known = (results or {}).get(test.id) or runner.stored_result(ws.data, spec, var, test.id)
        cards.append({"id": test.id, "group": test.group, "setup": test.setup, "spec": SPEC[test.id], "missing": runner.setup_missing(test, spec, var), "result": known})
    return cards


def _context(request: Request, ws: Workspace, results: dict[str, dict] | None = None) -> dict:
    spec = spec_from(request.query_params)
    var = request.query_params.get("v") or None
    data = ws.data
    usable = data.usable_columns()
    outcome = data.column(spec.y)
    context = workspace(ws, "tests") | {
        "spec": spec, "var": var, "usable": usable, "outcome": outcome,
        "predictors": [c for c in usable if not outcome or c.name != outcome.name],
        "group_columns": [c for c in data.columns if c.type not in ("empty", "constant")],
        "time_columns": [c for c in data.columns if is_time_like(c)],
        "numeric_columns": [c for c in usable if c.type in ("numeric", "ordinal")],
        "cards": _cards(ws, spec, var, results), "groups": GROUPS, "query": _setup_query(spec, var),
    }
    return context


@router.get("", name="tests")
async def tests(request: Request, ws: Workspace = Depends(get_workspace)):
    if ws.overview is None:
        return RedirectResponse(f"/d/{ws.dataset.id}/prepare?next=tests", status_code=303)
    context = await run_in_threadpool(_context, request, ws)
    template = "partials/tests_main.html" if request.headers.get("HX-Request") == "true" else "workspace/tests.html"
    return render(request, template, context)


@router.get("/run", name="run_test")
async def run_one(request: Request, ws: Workspace = Depends(get_workspace)):
    """One test card (HTMX)."""
    spec = spec_from(request.query_params)
    var = request.query_params.get("v") or None
    test_id = request.query_params.get("test", "")
    if test_id not in BY_ID:
        return render(request, "partials/test_card.html", {"card": None})
    result = await run_in_threadpool(runner.run_and_store, ws.data, spec, var, test_id)
    test = BY_ID[test_id]
    card = {"id": test.id, "group": test.group, "setup": test.setup, "spec": SPEC[test.id], "missing": runner.setup_missing(test, spec, var), "result": result}
    return render(request, "partials/test_card.html", {"card": card, "dataset": ws.dataset, "spec": spec, "var": var, "query": _setup_query(spec, var)})


@router.get("/run-all", name="run_all_tests")
async def run_all(request: Request, ws: Workspace = Depends(get_workspace)):
    """Every ready test at once; the list is re-rendered with its results (HTMX)."""
    spec = spec_from(request.query_params)
    var = request.query_params.get("v") or None
    results = await run_in_threadpool(runner.run_all, ws.data, spec, var)
    context = await run_in_threadpool(_context, request, ws, results)
    context["ran_all"] = True
    context["seconds"] = round(sum(r.get("seconds", 0) for r in results.values()), 2)
    context["n_tests"] = sum(1 for r in results.values() if r.get("p") is not None)
    context["expected_false"] = round(0.05 * context["n_tests"], 1)
    return render(request, "partials/tests_main.html", context)
