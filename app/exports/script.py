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

SUPPORTED = ("ols", "olshac", "wls", "rlm", "quantile", "fe", "re", "be", "fd", "iv", "liml", "gmm", "logit", "probit", "cloglog", "poisson", "negbin", "tobit",
             "gausslog", "gamma", "invgauss", "fraclogit", "beta", "glsar", "genpoisson", "zip", "zinb", "ologit", "oprobit", "lasso", "ridge", "enet",
             "arima", "var", "ardl", "ecm")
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
        "be": f"xtreg {y} {x}, be", "fd": f"regress D.({y}) D.({x}), noconstant vce(cluster {spec.entity})   // after xtset",
        "liml": f"ivregress liml {y} (endogenous = instruments) controls", "gmm": f"ivregress gmm {y} (endogenous = instruments) controls",
        "gausslog": f"glm {y} {x}, family(gaussian) link(log) vce(robust)", "gamma": f"glm {y} {x}, family(gamma) link(log)",
        "invgauss": f"glm {y} {x}, family(igaussian) link(log)", "fraclogit": f"fracreg logit {y} {x}", "beta": f"betareg {y} {x}   // user-written command",
        "glsar": f"prais {y} {x}, corc   // Cochrane-Orcutt iterations; needs tsset", "genpoisson": f"gnbreg {y} {x}   // closest built-in; Amarnama uses the GP-1 form",
        "zip": f"zip {y} {x}, inflate(_cons)", "zinb": f"zinb {y} {x}, inflate(_cons)", "ologit": f"ologit {y} {x}", "oprobit": f"oprobit {y} {x}",
        "lasso": f"lasso linear {y} {x}   // cross-validated penalty; Amarnama uses scikit-learn's LassoCV (5 folds)",
        "ridge": "// ridge: no built-in command in Stata (elasticnet with alpha(0) is the closest)", "enet": f"elasticnet linear {y} {x}",
        "arima": f"arima {y} {x}, arima(p,d,q)   // order chosen by AIC in Amarnama unless given", "var": f"var {y} {x}, lags(1/p)",
        "ardl": f"ardl {y} {x}, aic   // needs the user-written ardl command", "ecm": f"ardl {y} {x}, aic ec   // error-correction form",
    }[method]


WEIGHTED_NEWTON = '''
w = data["__w"].to_numpy()
w = w / w.mean()
FAMILY = "{family}"


def link(eta, y):
    if FAMILY == "logit":
        p = 1 / (1 + np.exp(-eta))
        return p, y - p, p * (1 - p)
    if FAMILY == "probit":
        p = np.clip(stats.norm.cdf(eta), 1e-12, 1 - 1e-12)
        lam = stats.norm.pdf(eta)
        return p, np.where(y == 1, lam / p, -lam / (1 - p)), np.where(y == 1, eta * lam / p + (lam / p) ** 2, -eta * lam / (1 - p) + (lam / (1 - p)) ** 2)
    mu = np.exp(np.clip(eta, -30, 30))
    return mu, y - mu, mu


n, k = Xs.shape
beta = np.zeros(k)
if FAMILY == "poisson":
    beta[0] = np.log(max(np.average(y, weights=w), 1e-3))
for _ in range(200):
    _, score, info = link(Xs @ beta, y)
    step = np.linalg.solve((Xs * (w * info)[:, None]).T @ Xs, Xs.T @ (w * score))
    beta = beta + step
    if np.max(np.abs(step)) < 1e-10:
        break
mu, score, info = link(Xs @ beta, y)
bread = np.linalg.inv((Xs * (w * info)[:, None]).T @ Xs)
meat = (Xs * (w ** 2 * score ** 2)[:, None]).T @ Xs
cov = n / (n - 1) * bread @ meat @ bread        # probability weights: weighted sandwich, Stata's n/(n-1)
params, se = beta / scale, np.sqrt(np.diag(cov)) / scale
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
'''


def _body(method: str, k: dict, spec: ModelSpec) -> str:
    names = k["names"]
    if k["weights"] is not None and method in ("logit", "probit", "poisson"):
        return WEIGHTED_NEWTON.replace("{family}", method) + TABLE.format(index='["_cons", *X]')
    if k["weights"] is not None and method == "ols":
        cluster = 'cov_type="cluster", cov_kwds={"groups": data["__cluster"].to_numpy()}, use_t=True' if k["clusters"] is not None else 'cov_type="HC1", use_t=True'
        return f'''w = data["__w"].to_numpy()
w = w / w.mean()                                  # probability weights: weighted least squares with the weighted sandwich
res = sm.WLS(y, Xs, weights=w).fit({cluster})
params, se = res.params / scale, res.bse / scale
stat, pvalues = res.tvalues, res.pvalues
''' + TABLE.format(index='["_cons", *X]')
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

    if method in ("be", "fd"):
        model = "BetweenOLS" if method == "be" else "FirstDifferenceOLS"
        const = 'exog.insert(0, "const", 1.0)\n' if method == "be" else ""
        fit = 'cov_type="unadjusted", debiased=True' if method == "be" else 'cov_type="clustered", cluster_entity=True, debiased=True'
        index = '["const", *X]' if method == "be" else "X"
        return f"""from linearmodels.panel import {model}

y = data[Y].to_numpy()
index = pd.MultiIndex.from_arrays([data["__entity"].astype(str), data["__time"]], names=["entity", "time"])
exog = pd.DataFrame(data[X].to_numpy(), index=index, columns=X)
{const}res = {model}(pd.Series(y, index=index), exog).fit({fit})
order = [c for c in {index} if c in res.params.index]
params, se = res.params[order].to_numpy(), res.std_errors[order].to_numpy()
stat, pvalues = res.tstats[order].to_numpy(), res.pvalues[order].to_numpy()
""" + TABLE.format(index='["_cons" if c == "const" else c for c in order]')
    if method in ("liml", "gmm"):
        cls = "IVLIML" if method == "liml" else "IVGMM"
        cov = '"robust"' if (method == "gmm" or k["robust"]) else '"unadjusted"'
        endog = [n for n in names if n in k["endog_names"]]
        return f"""from linearmodels.iv import {cls}

ENDOG = {json.dumps(endog, ensure_ascii=False)}
INSTRUMENTS = {json.dumps(k["instrument_names"], ensure_ascii=False)}
EXOG = [c for c in X if c not in ENDOG]
y = data[Y].to_numpy()
exog = pd.DataFrame(np.column_stack([np.ones(len(y)), data[EXOG].to_numpy()]), columns=["const", *EXOG])
res = {cls}(pd.Series(y), exog, data[ENDOG].reset_index(drop=True), data[INSTRUMENTS].reset_index(drop=True)).fit(cov_type={cov})
order = ["const", *EXOG, *ENDOG]
params, se = res.params[order].to_numpy(), res.std_errors[order].to_numpy()
stat, pvalues = res.tstats[order].to_numpy(), res.pvalues[order].to_numpy()
""" + TABLE.format(index='["_cons" if c == "const" else c for c in order]')
    if method in ("gausslog", "gamma", "invgauss"):
        fam = {"gausslog": "Gaussian", "gamma": "Gamma", "invgauss": "InverseGaussian"}[method]
        cov = '"HC1"' if k["robust"] else '"nonrobust"'
        return f"""res = sm.GLM(y, Xs, family=sm.families.{fam}(sm.families.links.Log())).fit(cov_type={cov}, maxiter=200)
params, se = np.asarray(res.params) / scale, np.asarray(res.bse) / scale
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
""" + TABLE.format(index='["_cons", *X]')
    if method == "fraclogit":
        return """res = sm.GLM(y, Xs, family=sm.families.Binomial()).fit(cov_type="HC1", maxiter=200)
params, se = np.asarray(res.params) / scale, np.asarray(res.bse) / scale
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
""" + TABLE.format(index='["_cons", *X]')
    if method == "beta":
        return """from statsmodels.othermod.betareg import BetaModel

res = BetaModel(y, Xs).fit(disp=0, maxiter=500)
k = Xs.shape[1]
params, se = np.asarray(res.params)[:k] / scale, np.asarray(res.bse)[:k] / scale
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
""" + TABLE.format(index='["_cons", *X]')
    if method == "glsar":
        return """model = sm.GLSAR(y, Xs, rho=1)
res = model.iterative_fit(maxiter=10)          # rows must be in time order
params, se = np.asarray(res.params) / scale, np.asarray(res.bse) / scale
stat, pvalues = params / se, np.asarray(res.pvalues)
""" + TABLE.format(index='["_cons", *X]')
    if method in ("genpoisson", "zip", "zinb"):
        build = {"genpoisson": ("GeneralizedPoisson(y, Xs, p=1)", 0),
                 "zip": ('ZeroInflatedPoisson(y, Xs, exog_infl=np.ones((len(y), 1)), inflation="logit")', 1),
                 "zinb": ('ZeroInflatedNegativeBinomialP(y, Xs, exog_infl=np.ones((len(y), 1)), inflation="logit", p=2)', 1)}[method]
        return f"""from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import GeneralizedPoisson

res = {build[0]}.fit(disp=0, method="bfgs", maxiter=3000)
k, offset = Xs.shape[1], {build[1]}
params = np.asarray(res.params)[offset:offset + k] / scale
se = np.asarray(res.bse)[offset:offset + k] / scale
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
""" + TABLE.format(index='["_cons", *X]')
    if method in ("ologit", "oprobit"):
        distr = "logit" if method == "ologit" else "probit"
        return f"""from statsmodels.miscmodels.ordinal_model import OrderedModel

y = data[Y].to_numpy().astype(int)             # the outcome as category codes 0, 1, 2, ...
res = OrderedModel(y, data[X].to_numpy(), distr="{distr}").fit(disp=0, method="bfgs", maxiter=1000)
p = len(X)
params, se = np.asarray(res.params)[:p], np.asarray(res.bse)[:p]
stat = params / se
pvalues = 2 * stats.norm.sf(np.abs(stat))
""" + TABLE.format(index="X")
    if method in ("lasso", "ridge", "enet"):
        model = {"lasso": "LassoCV(cv=5, random_state=0, alphas=60, max_iter=20000).fit(Z, y)",
                 "ridge": 'RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5, scoring="neg_mean_squared_error").fit(Z, y)',
                 "enet": "ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=5, random_state=0, alphas=60, max_iter=20000).fit(Z, y)"}[method]
        return f"""from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.preprocessing import StandardScaler

y = data[Y].to_numpy()
scaler = StandardScaler()
Z = scaler.fit_transform(data[X].to_numpy())
model = {model}
beta = model.coef_ / scaler.scale_
intercept = float(model.intercept_ - np.sum(beta * scaler.mean_))
params = np.concatenate([[intercept], beta])
se = stat = pvalues = np.full(len(params), np.nan)      # penalized estimators have no standard errors
""" + TABLE.format(index='["_cons", *X]')
    if method == "arima":
        return f"""import itertools
import warnings

from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.simplefilter("ignore")
y = data[Y].to_numpy()
d = {int(spec.diff or 0)}
scale = np.sqrt(np.mean(data[X].to_numpy() ** 2, axis=0))
scale = np.where(scale == 0, 1.0, scale)
Xn = data[X].to_numpy() / scale
trend = "c" if d == 0 else "n"
AUTO = {spec.ar is None and spec.ma is None}
top = 2 if len(y) <= 2000 else 1
grid = list(itertools.product(range(top + 1), range(top + 1))) if AUTO else [({spec.ar or 0}, {spec.ma or 0})]
best = None
for p, q in grid:
    try:
        fitted = SARIMAX(y, exog=Xn, order=(p, d, q), trend=trend).fit(disp=False, maxiter=200)
    except (np.linalg.LinAlgError, ValueError):
        continue
    if np.isfinite(fitted.aic) and (best is None or fitted.aic < best[0].aic):
        best = (fitted, p, q)
res, p, q = best
params, se, pv = np.asarray(res.params), np.asarray(res.bse), np.asarray(res.pvalues)
names, coef, errs, pvalues_list = [], [], [], []
k = 0
if trend == "c":
    names.append("_cons"); coef.append(params[0]); errs.append(se[0]); pvalues_list.append(pv[0]); k = 1
for j, name in enumerate(X):
    names.append(name); coef.append(params[k + j] / scale[j]); errs.append(se[k + j] / scale[j]); pvalues_list.append(pv[k + j])
k += len(X)
for lag in range(1, p + 1):
    names.append(f"AR({{lag}})"); coef.append(params[k]); errs.append(se[k]); pvalues_list.append(pv[k]); k += 1
for lag in range(1, q + 1):
    names.append(f"MA({{lag}})"); coef.append(params[k]); errs.append(se[k]); pvalues_list.append(pv[k]); k += 1
params, se, pvalues = np.array(coef), np.array(errs), np.array(pvalues_list)
stat = params / se
""" + TABLE.format(index="names")
    if method == "var":
        lags_line = str(int(spec.lags)) if spec.lags else 'max(1, int(model.select_order(maxlags=max_lag).selected_orders.get("aic", 1)))'
        return f"""import warnings

from statsmodels.tsa.api import VAR

warnings.simplefilter("ignore")
y = data[Y].to_numpy()
columns = [Y] + X
frame = pd.DataFrame(np.column_stack([y, data[X].to_numpy()]), columns=[f"v{{i}}" for i in range(len(columns))])
labels = {json.dumps([k["outcome"], *names], ensure_ascii=False)}
max_lag = max(1, min(int({spec.lags or 4}), len(y) // (3 * len(columns)) - 1, 8))
model = VAR(frame)
lags = {lags_line}
res = model.fit(lags)
index, params, se, pvalues = [], [], [], []
for label in res.params.index:
    index.append("_cons" if label == "const" else f"{{labels[int(label.split('.')[1][1:])]}} (t−{{label.split('.')[0][1:]}})")
    params.append(float(res.params.loc[label, "v0"])); se.append(float(res.stderr.loc[label, "v0"])); pvalues.append(float(res.pvalues.loc[label, "v0"]))
params, se, pvalues = np.array(params), np.array(se), np.array(pvalues)
stat = params / se
""" + TABLE.format(index="index")
    if method in ("ardl", "ecm"):
        return f"""import warnings

from statsmodels.tsa.ardl import ARDL, UECM, ardl_select_order

warnings.simplefilter("ignore")
yy = pd.Series(data[Y].to_numpy(), name="y")
exog = pd.DataFrame(data[X].to_numpy(), columns=[f"x{{j}}" for j in range(len(X))])
labels = {json.dumps(names, ensure_ascii=False)}
OUTCOME = {json.dumps(k["outcome"], ensure_ascii=False)}
max_order = int({spec.lags or 2})
selected = ardl_select_order(yy, max_order, exog, max_order, trend="c", ic="aic", glob=False)
result = selected.model.fit()
if "{method}" == "ecm":
    try:
        result = UECM.from_ardl(result.model).fit()
    except ValueError:
        ar = selected.model.ar_lags
        lags = max(1, max(ar) if ar else 1)
        order = {{name: max(1, max(v)) for name, v in selected.model.dl_lags.items()}}
        result = UECM(yy, lags, exog, order, trend="c").fit()


def pretty(label):
    base, _, lag = label.partition(".L")
    base = OUTCOME if base == "y" else labels[int(base[1:])] if base.startswith("x") and base[1:].isdigit() else base
    return f"{{base}} (t−{{lag}})" if lag and lag != "0" else base


def pretty_ecm(label):
    delta = label.startswith("D.")
    core = label[2:] if delta else label
    core = core.replace(".L1", "").replace(".L", " (t−") + (")" if ".L" in label and not label.endswith(".L1") else "")
    mapped = core
    for j, name in enumerate(labels):
        mapped = mapped.replace(f"x{{j}}", name)
    mapped = mapped.replace("y", OUTCOME, 1) if mapped.startswith("y") else mapped
    return f"Δ{{mapped}}" if delta else f"{{mapped}} (t−1)"


index = ["_cons" if label == "const" else (pretty_ecm(str(label)) if "{method}" == "ecm" else pretty(str(label).replace("D.", "Δ"))) for label in result.params.index]
params, se, pvalues = np.asarray(result.params), np.asarray(result.bse), np.asarray(result.pvalues)
stat = params / se
""" + TABLE.format(index="index")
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
    if k.get("weights") is not None:
        frame["__w"] = k["weights"]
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
    if method in ("ols", "olshac", "wls", "rlm", "quantile", "logit", "probit", "poisson", "negbin", "cloglog", "tobit", "gausslog", "gamma", "invgauss",
                  "fraclogit", "beta", "glsar", "genpoisson", "zip", "zinb"):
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
