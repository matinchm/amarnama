"""Compare two saved models: likelihood-ratio test (nested models) and information criteria (any models)."""

from scipy import stats

from app.regression.postestimation import PostError


def _parameters(snapshot: dict) -> int | None:
    """Number of estimated parameters, recovered from AIC = -2 lnL + 2 k."""
    fit = snapshot["fit"]
    if fit.get("aic") is None or fit.get("logLik") is None:
        return None
    return int(round((fit["aic"] + 2 * fit["logLik"]) / 2))


def compare(a: dict, b: dict) -> dict:
    """a and b are saved-model snapshots. The LR test assumes one model is a restricted version of the other (the user's claim;
    it cannot be verified from the numbers alone) and that both used the same observations."""
    if a["outcome"] != b["outcome"]:
        raise PostError("cmp.differentOutcome")
    ka, kb = _parameters(a), _parameters(b)
    if ka is None or kb is None:
        raise PostError("cmp.noLikelihood")
    ia = {"label": a["label"], "method": a["method"], "n": a["n"], "k": ka, "logLik": a["fit"]["logLik"], "aic": a["fit"]["aic"], "bic": a["fit"]["bic"]}
    ib = {"label": b["label"], "method": b["method"], "n": b["n"], "k": kb, "logLik": b["fit"]["logLik"], "aic": b["fit"]["aic"], "bic": b["fit"]["bic"]}
    out = {"models": [ia, ib], "best_aic": min((ia, ib), key=lambda m: m["aic"])["label"], "best_bic": min((ia, ib), key=lambda m: m["bic"])["label"],
           "same_n": a["n"] == b["n"], "lr": None}
    big, small = (ia, ib) if ia["k"] > ib["k"] else (ib, ia)
    if a["n"] == b["n"] and big["k"] > small["k"] and big["logLik"] >= small["logLik"] - 1e-8:
        stat = 2 * (big["logLik"] - small["logLik"])
        df = big["k"] - small["k"]
        out["lr"] = {"stat": float(stat), "df": df, "p": float(stats.chi2.sf(stat, df)), "unrestricted": big["label"], "restricted": small["label"]}
    return out
