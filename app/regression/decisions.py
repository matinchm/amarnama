"""The audit trail of a specification: what the advisor recommended, which method was used, and every diagnostic test the
user had run for these variables at that moment. It is stored with saved models and printed in the report as
"How this specification was chosen"."""

from app.datasets.typing import TypedDataset
from app.hypothesis import runner
from app.hypothesis.catalog import TESTS
from app.regression import advisor
from app.regression.engine import resolve_method
from app.regression.spec import ModelSpec


def collect(ds: TypedDataset, spec: ModelSpec, model: dict | None = None) -> dict:
    outcome = ds.column(spec.y)
    recommended = advisor.recommend(ds, outcome, spec) if outcome is not None else []
    chosen = resolve_method(ds, spec)
    flags = {"robust": model["se_type"] == "robust" if model else bool(spec.robust)}
    tests = []
    for test in TESTS:
        result = runner.stored_result(ds, spec, None, test.id)
        if result and result.get("status") == "ok":
            tests.append({"id": test.id, "stat": result["stat"], "p": result["p"], "problem": result["problem"], "n": result.get("n")})
    background = advisor.summary(ds, outcome, spec) if outcome is not None else {"count": 0, "flagged": []}
    return {
        "advisor_version": advisor.ADVISOR_VERSION, "background": background,
        "recommended": [{"id": r["id"], "flags": r["flags"], "source": r["source"], "reason": r["reason"]} for r in recommended],
        "chosen": chosen, "flags": flags,
        "chosen_was_recommended": any(r["id"] == chosen and (not r["flags"].get("robust") or flags["robust"]) for r in recommended),
        "tests": tests,
    }
