"""A reproducible bundle for a fitted model: the exact analysis data (CSV) and a standalone Python script that fits the
same model with statsmodels / linearmodels and prints the coefficient table.

The CSV holds what the estimator received: the outcome, every predictor as built (dummies, squares, interactions, logs),
the entity / time / cluster codes and the instruments. The script therefore needs no knowledge of how the app cleans or
types data, and reproduces the app's numbers. Each script starts with the equivalent Stata command as a comment;
where no equivalent exists the comment says so."""

import io
import json
import zipfile

import numpy as np
import pandas as pd

from app.regression.spec import ModelSpec

SUPPORTED = ("ols", "olshac", "wls", "rlm", "quantile", "fe", "re", "iv", "logit", "probit", "cloglog", "poisson", "negbin", "tobit")
DATA_NAME = "analysis_data.csv"

HEADER = '''"""Reproduces the Amarnama model "{title}".

Run:  pip install numpy pandas scipy statsmodels linearmodels   (Python 3.10+)
      python reproduce.py            (analysis_data.csv must be in the same folder)

Stata equivalent (documentation, not executed):
{stata}
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

data = pd.read_csv("{data}")
Y = "__y"
X = {x}              # predictors exactly as the app built them
'''

SCALED = '''
def scaled(frame):
    """[1, X / rms]: a squared term can be 15 orders of magnitude larger than the intercept column."""
    scale = np.sqrt(np.mean(frame.to_numpy() ** 2, axis=0))
    scale = np.where(scale == 0, 1.0, scale)
    return sm.add_constant(frame.to_numpy() / scale, has_constant="add"), np.concatenate([[1.0], scale])


Xs, scale = scaled(data[X])
y = data[Y].to_numpy()
'''

TABLE = '''
table = pd.DataFrame({{"coef": params, "se": se, "stat": stat, "p": pvalues}}, index={index})
pd.set_option("display.width", 160)
print(table.round(6))
table.to_csv("coefficients_reproduced.csv")
'''


def stata_command(spec: ModelSpec, method: str, names: list[str], y: str, robust: bool) -> str:
    x = " ".join(f"`{n}'" if " " in n or "=" in n else n for n in names)
    opts = ", vce(robust)" if robust and method in ("ols", "logit", "probit", "poisson", "negbin") else ""
    return {
        "ols": f"regress {y} {x}{opts}" + (f", vce(cluster {spec.cluster})" if spec.cluster else ""),
        "olshac": f"newey {y} {x}, lag(L)   // L = floor(4*(n/100)^(2/9)); needs tsset",
        "wls": f"// feasible WLS: regress {y} {x} [aweight=1/exp(fitted log e^2)]  (no single Stata command)",
        "rlm": f"rreg {y} {x}   // Stata's rreg uses Huber then biweight iterations; Amarnama uses Huber only",
        "quantile": f"qreg {y} {x}, quantile({spec.tau})",
        "fe": f"xtreg {y} {x}, fe vce(cluster {spec.entity})",
        "re": f"xtreg {y} {x}, re vce(cluster {spec.entity})",
        "iv": f"ivregress 2sls {y} (endogenous = instruments) controls" + (", vce(robust)" if robust else ""),
        "logit": f"logit {y} {x}{opts}", "probit": f"probit {y} {x}{opts}", "cloglog": f"cloglog {y} {x}",
        "poisson": f"poisson {y} {x}{opts}", "negbin": f"nbreg {y} {x}{opts}",
        "tobit": f"tobit {y} {x}, ll(0)   // lower limit = the observed minimum",
    }[method]


def _body(method: str, k: dict, spec: ModelSpec) -> str:
    names = k["names"]
    if method == "ols":
        if k["clusters"] is not None:
            fit = 'model.fit(cov_type="cluster", cov_kwds={"groups": data["__cluster"].to_numpy()}, use_t=True)'
        elif k["robust"]:
            fit = 'model.fit(cov_type="HC1", use_t=True)'
        else:
            fit = "model.fit()"
        return f'''model = sm.OLS(y, Xs)
res = {fit}
params, se = res.params / scale, res.bse / scale
stat, pvalues = res.tvalues, res.pvalues
''' + TABLE.format(index='["_cons", *X]')
    if method == "olshac":
        return '''lags = max(1, int(4 * (len(y) / 100) ** (2 / 9)))        # Newey-West rule of thumb
res = sm.OLS(y, Xs).fit(cov_type="HAC", cov_kwds={"maxlags": lags}, use_t=True)
params, se = res.params / scale, res.bse / scale
stat, pvalues = res.tvalues, res.pvalues
''' + TABLE.format(index='["_cons", *X]')
    if method == "wls":
        return '''first = sm.OLS(y, Xs).fit()
aux = sm.OLS(np.log(np.maximum(np.asarray(first.resid) ** 2, 1e-12)), Xs).fit()
weights = np.exp(-np.asarray(aux.fittedvalues))
weights = weights / weights.mean()
res = sm.WLS(y, Xs, weights=weights).fit()
params, se = res.params / scale, res.bse / scale
stat, pvalues = res.tvalues, res.pvalues
''' + TABLE.format(index='["_cons", *X]')
    if method == "rlm":
        return '''res = sm.RLM(y, Xs, M=sm.robust.norms.HuberT()).fit()
params, se = np.asarray(res.params) / scale, np.asarray(res.bse) / scale
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
''' + TABLE.format(index='["_cons", *X]')
    if method == "quantile":
        return f'''res = sm.QuantReg(y, Xs).fit(q={spec.tau}, max_iter=5000)
params, se = np.asarray(res.params) / scale, np.asarray(res.bse) / scale
stat, pvalues = res.tvalues, res.pvalues
''' + TABLE.format(index='["_cons", *X]')
    if method in ("fe", "re"):
        model = "PanelOLS" if method == "fe" else "RandomEffects"
        extra = ", entity_effects=True, drop_absorbed=True" if method == "fe" else ""
        const = "" if method == "fe" else '\nexog.insert(0, "const", 1.0)'
        fit = 'cov_type="clustered", cluster_entity=True' + ("" if method == "fe" else ", debiased=True")
        return f'''from linearmodels.panel import {model}

index = pd.MultiIndex.from_arrays([data["__entity"].astype(str), data["__time"]], names=["entity", "time"])
exog = pd.DataFrame(data[X].to_numpy(), index=index, columns=X){const}
res = {model}(pd.Series(data[Y].to_numpy(), index=index), exog{extra}).fit({fit})
order = [c for c in (["const"] if "{method}" == "re" else []) + X if c in res.params.index]
params, se = res.params[order].to_numpy(), res.std_errors[order].to_numpy()
stat, pvalues = res.tstats[order].to_numpy(), res.pvalues[order].to_numpy()
''' + TABLE.format(index='["_cons" if c == "const" else c for c in order]')
    if method == "iv":
        endog = [n for n in names if n in k["endog_names"]]
        return f'''from linearmodels.iv import IV2SLS

ENDOG = {json.dumps(endog, ensure_ascii=False)}
INSTRUMENTS = {json.dumps(k["instrument_names"], ensure_ascii=False)}
EXOG = [c for c in X if c not in ENDOG]
y = data[Y].to_numpy()
exog = pd.DataFrame(np.column_stack([np.ones(len(y)), data[EXOG].to_numpy()]), columns=["const", *EXOG])
res = IV2SLS(pd.Series(data[Y].to_numpy()), exog, data[ENDOG].reset_index(drop=True), data[INSTRUMENTS].reset_index(drop=True)).fit(cov_type={'"robust"' if k["robust"] else '"unadjusted"'})
order = ["const", *EXOG, *ENDOG]
params, se = res.params[order].to_numpy(), res.std_errors[order].to_numpy()
stat, pvalues = res.tstats[order].to_numpy(), res.pvalues[order].to_numpy()
''' + TABLE.format(index='["_cons" if c == "const" else c for c in order]')
    if method in ("logit", "probit", "poisson", "negbin"):
        cls = {"logit": "sm.Logit(y, Xs)", "probit": "sm.Probit(y, Xs)", "poisson": "sm.Poisson(y, Xs)",
               "negbin": 'sm.NegativeBinomial(y, Xs, loglike_method="nb2")'}[method]
        cov = ', cov_type="HC1"' if k["robust"] else ""
        return f'''res = {cls}.fit(disp=0, maxiter=300{cov})
k = Xs.shape[1]
params, se = np.asarray(res.params)[:k] / scale, np.asarray(res.bse)[:k] / scale
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
''' + TABLE.format(index='["_cons", *X]')
    if method == "cloglog":
        return '''res = sm.GLM(y, Xs, family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit(maxiter=300)
params, se = np.asarray(res.params) / scale, np.asarray(res.bse) / scale
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
''' + TABLE.format(index='["_cons", *X]')
    if method == "tobit":
        return '''from statsmodels.base.model import GenericLikelihoodModel


class Tobit(GenericLikelihoodModel):
    """Normal regression, left-censored at `left` (the observed minimum)."""

    def __init__(self, endog, exog, left, **kwargs):
        super().__init__(endog, exog, **kwargs)
        self.left = left

    def nloglikeobs(self, params):
        beta, sigma = params[:-1], np.exp(params[-1])
        xb = self.exog @ beta
        censored = self.endog <= self.left
        ll = np.where(censored, stats.norm.logcdf((self.left - xb) / sigma), stats.norm.logpdf((self.endog - xb) / sigma) - np.log(sigma))
        return -ll


start = sm.OLS(y, Xs).fit()
start_params = np.append(np.asarray(start.params), np.log(np.std(start.resid)))
res = Tobit(y, Xs, float(np.min(y))).fit(start_params=start_params, method="bfgs", maxiter=2000, disp=0)
k = Xs.shape[1]
params, se = np.asarray(res.params)[:k] / scale, np.asarray(res.bse)[:k] / scale
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
''' + TABLE.format(index='["_cons", *X]')
    raise ValueError(method)


def design_frame(k: dict) -> pd.DataFrame:
    frame = pd.DataFrame({"__y": k["y"]})
    for j, name in enumerate(k["names"]):
        frame[name] = k["X"][:, j]
    if k["entities"] is not None:
        frame["__entity"] = k["entities"]
        frame["__time"] = k["time_rank"] if k["time_rank"] is not None else 0
    if k["clusters"] is not None:
        frame["__cluster"] = k["clusters"]
    if k["instruments"] is not None:
        for j, name in enumerate(k["instrument_names"]):
            frame[name] = k["instruments"][:, j]
    return frame


def build_bundle(keep: dict, spec: ModelSpec, model: dict, dataset_name: str) -> bytes | None:
    """A zip with reproduce.py, analysis_data.csv and a short README; None for methods the export does not cover yet."""
    method = keep["method"]
    if method not in SUPPORTED:
        return None
    k = dict(keep)
    k["outcome_binary"] = model["y"]["type"] == "binary"
    k["robust"] = model["se_type"] == "robust"
    k["endog_names"] = [n for n, meta in keep["sources"].items() if meta and meta.get("source") in spec.endog]
    stata = "\n".join("//   " + line for line in stata_command(spec, method, keep["names"], keep["outcome"], k["robust"]).split("\n"))
    title = f"{method} — {keep['outcome']}"
    log_note = ""
    if keep["use_log"]:
        log_note = "# NOTE: the outcome in analysis_data.csv is already log-transformed (log was switched on in the app).\n"
    script = HEADER.format(title=title.replace('"', "'"), stata=stata.replace('"""', "'''"), data=DATA_NAME,
                           x=json.dumps(keep["names"], ensure_ascii=False)) + log_note
    if method in ("ols", "olshac", "wls", "rlm", "quantile", "logit", "probit", "poisson", "negbin", "cloglog", "tobit"):
        script += SCALED
    script += _body(method, k, spec)
    frame = design_frame(k)
    csv = frame.to_csv(index=False)
    readme = (f"Amarnama reproducible bundle\nDataset: {dataset_name}\nModel: {method}, outcome {keep['outcome']}, n = {model['n']}\n\n"
              f"analysis_data.csv  the exact rows and columns the estimator received\nreproduce.py       fits the model and writes coefficients_reproduced.csv\n")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("reproduce.py", script)
        z.writestr(DATA_NAME, csv)
        z.writestr("README.txt", readme)
    return out.getvalue()


def numeric_check(keep: dict) -> bool:
    return bool(np.all(np.isfinite(keep["X"])))
