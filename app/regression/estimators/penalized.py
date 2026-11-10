"""Lasso and ridge with a 5-fold cross-validated penalty (scikit-learn). No standard errors by design."""

import numpy as np
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.preprocessing import StandardScaler

from app.regression.diagnostics import message
from app.regression.estimators.common import Context, thin

FOLDS = 5


def fit_penalized(ctx: Context, kind: str) -> dict:
    scaler = StandardScaler()
    Z = scaler.fit_transform(ctx.X)
    if kind == "lasso":
        model = LassoCV(cv=FOLDS, random_state=0, alphas=60, max_iter=20000).fit(Z, ctx.y)   # alphas=int: size of the penalty grid
        cv_mse = float(np.min(model.mse_path_.mean(axis=1)))
    elif kind == "enet":
        model = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=FOLDS, random_state=0, alphas=60, max_iter=20000).fit(Z, ctx.y)
        cv_mse = float(np.min(model.mse_path_.mean(axis=-1)))
    else:
        model = RidgeCV(alphas=np.logspace(-3, 3, 50), cv=FOLDS, scoring="neg_mean_squared_error").fit(Z, ctx.y)
        cv_mse = float(-model.best_score_)

    beta = model.coef_ / scaler.scale_                               # back to the original units
    intercept = float(model.intercept_ - np.sum(beta * scaler.mean_))
    sd_y = float(np.std(ctx.y, ddof=1))
    blank = {"se": float("nan"), "stat": float("nan"), "p": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rows = [{"name": "_cons", "meta": None, "group": None, "b": intercept, **blank}]
    for j, predictor in enumerate(ctx.predictors):
        sb = float(model.coef_[j] / sd_y) if sd_y else 0.0          # coef_ is per standard deviation of x
        rows.append({"name": predictor["name"], "meta": predictor["meta"], "group": None, "b": float(beta[j]), **blank,
                     "sb": sb, "slo": sb, "shi": sb, "selected": bool(abs(beta[j]) > 1e-10)})
    ctx.warnings.append(message("warn.penalized"))
    fitted = model.predict(Z)
    return {"rows": rows, "se_type": "none",
            "fit": {"lambda": float(model.alpha_), "cvMse": cv_mse, "r2": float(model.score(Z, ctx.y)),
                    "selected": int(sum(r.get("selected", False) for r in rows)), "total": len(ctx.predictors)},
            "plot": {"actual": thin(ctx.y), "fitted": thin(fitted), "resid": thin(ctx.y - fitted)}}
