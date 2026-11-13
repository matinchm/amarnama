"""The catalogue of statistical tests and how to run each one.

Every test is `run(inputs) -> result` where result is a language-neutral dict:
    stat, p        main statistic and p-value (None when the test has no p-value)
    problem        True when the test flags a problem, False when not, None when it only informs
    details        extra numbers [(label, value)], labels are plain symbols or dictionary keys starting with "tst."
    suggest        regression methods that fix the problem: ["wls", "ols:robust", ...]
Texts live in the dictionaries: tst.<id>.name | what | problem | ok, so results stay translatable.
"""

import warnings
from dataclasses import dataclass
from collections.abc import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import (acorr_breusch_godfrey, acorr_ljungbox, breaks_cusumolsresid, het_breuschpagan, het_goldfeldquandt, het_white,
                                          linear_reset)
from statsmodels.stats.outliers_influence import OLSInfluence
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import adfuller, coint, grangercausalitytests, kpss

from app.hypothesis.inputs import MAX_ROWS_SLOW, TestInputs, Unavailable
from app.regression.diagnostics import VIF_LIMIT, vif
from app.regression.estimators.common import scaled_design

ALPHA = 0.05

GROUPS = ("heteroskedasticity", "normality", "autocorrelation", "specification", "collinearity", "stationarity", "panel", "endogeneity", "count", "binary")
# which inputs a test needs, shown next to it: y (outcome), x (predictors), entity, iv, var, group
SETUPS = ("model", "series", "panel", "iv", "count", "binary", "groups", "pair")


@dataclass(frozen=True)
class TestDef:
    id: str
    group: str
    setup: str
    run: Callable[[TestInputs], dict]


def _res(stat, p, problem, *, details=(), suggest=()) -> dict:
    return {"stat": None if stat is None else float(stat), "p": None if p is None else float(p), "problem": problem,
            "details": [(k, None if v is None else float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in details],
            "suggest": list(suggest)}


def _p_problem(p: float) -> bool:
    return bool(p < ALPHA)


# ---------------------------------------------------------------- heteroskedasticity

def _bp(i: TestInputs) -> dict:
    o = i.ols()
    lm, p, f, fp = het_breuschpagan(o["resid"], o["X"])
    return _res(lm, p, _p_problem(p), details=[("F", f), ("p(F)", fp)], suggest=["ols:robust", "wls"])


def _white(i: TestInputs) -> dict:
    o = i.ols()
    if o["k"] > 25:
        raise Unavailable("tst.tooManyVars")
    lm, p, f, fp = het_white(o["resid"], o["X"])
    return _res(lm, p, _p_problem(p), details=[("F", f), ("p(F)", fp)], suggest=["ols:robust", "wls"])


def _gq(i: TestInputs) -> dict:
    o = i.ols()
    mat = o["mat"]
    numeric_cols = [j for j, p in enumerate(mat["predictors"]) if p["meta"]["kind"] == "numeric"]
    if not numeric_cols:
        raise Unavailable("tst.needNumericX")
    f, p, _ = het_goldfeldquandt(o["y"], o["X"], idx=numeric_cols[0] + 1, alternative="two-sided")
    return _res(f, p, _p_problem(p), details=[("tst.sortedBy", mat["names"][numeric_cols[0]])], suggest=["ols:robust", "wls"])


# ---------------------------------------------------------------- normality and outliers

def _jb(i: TestInputs) -> dict:
    o = i.ols()
    jb, p, skew, kurt = jarque_bera(o["resid"])
    return _res(jb, p, _p_problem(p), details=[("tst.skewness", skew), ("tst.kurtosis", kurt)], suggest=["rlm", "quantile"])


def _shapiro(i: TestInputs) -> dict:
    o = i.ols()
    resid = o["resid"][i.subsample_index(len(o["resid"]))]
    w, p = stats.shapiro(resid)
    return _res(w, p, _p_problem(p), details=[("n", len(resid))], suggest=["rlm", "quantile"])


def _dagostino(i: TestInputs) -> dict:
    name, values = i.series()
    k2, p = stats.normaltest(values)
    return _res(k2, p, _p_problem(p), details=[("tst.variable", name), ("tst.skewness", stats.skew(values)), ("tst.kurtosis", stats.kurtosis(values, fisher=False))])


def _cook(i: TestInputs) -> dict:
    o = i.ols()
    if o["n"] > MAX_ROWS_SLOW:
        raise Unavailable("tst.tooManyRows")
    d = OLSInfluence(o["result"]).cooks_distance[0]
    limit = 4 / o["n"]
    count = int(np.sum(d > limit))
    return _res(float(d.max()), None, bool(d.max() > 0.5 or count / o["n"] > 0.10), details=[("tst.influential", count), ("tst.limit", limit)], suggest=["rlm", "quantile"])


# ---------------------------------------------------------------- autocorrelation

def _dw(i: TestInputs) -> dict:
    o = i.ols()
    d = durbin_watson(o["resid"])
    return _res(d, None, bool(d < 1.5 or d > 2.5), details=[("tst.rho", 1 - d / 2)], suggest=["olshac", "glsar"])


def _bg(i: TestInputs) -> dict:
    o = i.ols()
    lm, p, f, fp = acorr_breusch_godfrey(o["result"], nlags=2)
    return _res(lm, p, _p_problem(p), details=[("F", f), ("p(F)", fp), ("tst.lags", 2)], suggest=["olshac", "glsar"])


def _ljung(i: TestInputs) -> dict:
    o = i.ols()
    table = acorr_ljungbox(i.head(o["resid"]), lags=[min(10, max(2, o["n"] // 5))], return_df=True)
    q, p = float(table["lb_stat"].iloc[0]), float(table["lb_pvalue"].iloc[0])
    return _res(q, p, _p_problem(p), details=[("tst.lags", int(table.index[0]))], suggest=["olshac", "glsar"])


# ---------------------------------------------------------------- specification

def _reset(i: TestInputs) -> dict:
    o = i.ols()
    r = linear_reset(o["result"], power=3, use_f=True)
    return _res(r.fvalue, r.pvalue, _p_problem(float(r.pvalue)), details=[("df", int(r.df_num))])


# ---------------------------------------------------------------- collinearity

def _vif(i: TestInputs) -> dict:
    mat = i.matrix()
    if mat["X"].shape[1] < 2:
        raise Unavailable("tst.needTwoX")
    values = vif(mat["X"])
    worst = int(np.argmax(values))
    Xc, _ = scaled_design(mat["X"])
    cond = float(np.linalg.cond(Xc / np.linalg.norm(Xc, axis=0)))
    return _res(max(values), None, bool(max(values) > VIF_LIMIT), details=[("tst.worst", mat["names"][worst]), ("tst.condition", cond)], suggest=["ridge", "lasso"])


# ---------------------------------------------------------------- stationarity

def _adf(i: TestInputs) -> dict:
    name, values = i.series()
    values = i.head(values)
    maxlag = max(0, min(12, int(12 * (len(values) / 100) ** 0.25), len(values) // 2 - 4))       # statsmodels requires maxlag < n/2 - 1 - trend terms
    c = adfuller(values, maxlag=maxlag, regression="c", autolag="AIC")
    ct = adfuller(values, maxlag=maxlag, regression="ct", autolag="AIC")
    return _res(c[0], c[1], bool(c[1] >= ALPHA), details=[("tst.variable", name), ("tst.lags", c[2]), ("tst.statTrend", ct[0]), ("tst.pTrend", ct[1])])


def _kpss(i: TestInputs) -> dict:
    name, values = i.series()
    values = i.head(values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, lags, _ = kpss(values, regression="c", nlags="auto")
    return _res(stat, p, _p_problem(p), details=[("tst.variable", name), ("tst.lags", lags)])


def _coint(i: TestInputs) -> dict:
    i.numeric_y()
    mat = i.matrix()
    cols = [j for j, p in enumerate(mat["predictors"]) if p["meta"]["kind"] == "numeric"]
    if not cols:
        raise Unavailable("tst.needNumericX")
    t, p, _ = coint(i.head(mat["y"]), i.head(mat["X"][:, cols[0]]))
    return _res(t, p, bool(p >= ALPHA), details=[("tst.pair", mat["names"][cols[0]])])


def _granger(i: TestInputs) -> dict:
    i.numeric_y()
    mat = i.matrix()
    cols = [j for j, p in enumerate(mat["predictors"]) if p["meta"]["kind"] == "numeric"]
    if not cols:
        raise Unavailable("tst.needNumericX")
    x = mat["X"][:, cols[0]]
    out = []
    for label, data in (("x→y", np.column_stack([mat["y"], x])), ("y→x", np.column_stack([x, mat["y"]]))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            test = grangercausalitytests(i.head(data), maxlag=2, verbose=False)
        f, p, *_ = test[2][0]["ssr_ftest"]
        out.append((label, f, p))
    return _res(out[0][1], out[0][2], _p_problem(out[0][2]), details=[("tst.pair", mat["names"][cols[0]]), ("tst.reverse", out[1][2])])


# ---------------------------------------------------------------- panel

def _hausman(i: TestInputs) -> dict:
    from linearmodels.panel import PanelOLS, RandomEffects

    panel = i.panel()
    y, X = panel["y"], panel["X"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe = PanelOLS(y, X, entity_effects=True, drop_absorbed=True).fit(cov_type="unadjusted")
        re = RandomEffects(y, X).fit(cov_type="unadjusted")
    common = [c for c in fe.params.index if c in re.params.index]
    if not common:
        raise Unavailable("tst.noVariation")
    diff = fe.params[common].to_numpy() - re.params[common].to_numpy()
    vdiff = fe.cov.loc[common, common].to_numpy() - re.cov.loc[common, common].to_numpy()
    stat = float(diff @ np.linalg.pinv(vdiff) @ diff)
    stat = max(stat, 0.0)
    df = len(common)
    p = float(stats.chi2.sf(stat, df))
    return _res(stat, p, _p_problem(p), details=[("df", df), ("tst.entities", panel["entities"])], suggest=["fe"] if p < ALPHA else ["re"])


def _poolability(i: TestInputs) -> dict:
    from linearmodels.panel import PanelOLS

    panel = i.panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe = PanelOLS(panel["y"], panel["X"], entity_effects=True, drop_absorbed=True).fit()
    test = fe.f_pooled
    return _res(test.stat, test.pval, _p_problem(float(test.pval)), details=[("tst.entities", panel["entities"])], suggest=["fe", "re"])


# ---------------------------------------------------------------- endogeneity (instrumental variables)

def _iv_fit(i: TestInputs):
    from linearmodels.iv import IV2SLS

    if "iv" in i._cache:
        return i._cache["iv"]
    i.numeric_y()
    if not i.endog:
        raise Unavailable("tst.needEndog")
    if len(i.inst) < len(i.endog):
        raise Unavailable("tst.needInstruments")
    exog_names = [n for n in i.xs if n not in i.endog and n not in i.inst]
    inputs = TestInputs(i.ds, i.y, [*exog_names, *i.endog], i.entity)
    inst_inputs = TestInputs(i.ds, i.y, list(i.inst), i.entity)
    mat = inputs.matrix(list(i.inst))
    inst = inst_inputs.matrix(list(i.endog))
    # use rows complete in both: simple approach, require equal masks by re-deriving on the intersection
    keep = mat["mask"] & inst["mask"]
    base = np.where(keep[mat["mask"]])[0]
    base_inst = np.where(keep[inst["mask"]])[0]
    names = mat["names"]
    endog_idx = [j for j, p in enumerate(mat["predictors"]) if p["meta"]["source"] in i.endog]
    exog_idx = [j for j in range(len(names)) if j not in endog_idx]
    if not endog_idx:
        raise Unavailable("tst.needEndog")
    X = mat["X"][base]
    exog = pd.DataFrame(np.column_stack([np.ones(len(base)), X[:, exog_idx]]), columns=["const", *[names[j] for j in exog_idx]])
    endog = pd.DataFrame(X[:, endog_idx], columns=[names[j] for j in endog_idx])
    z = inst["X"][base_inst]
    instruments = pd.DataFrame(z, columns=[f"z{k}" for k in range(z.shape[1])])
    result = IV2SLS(pd.Series(mat["y"][base], name="y"), exog, endog, instruments).fit(cov_type="unadjusted")
    i._cache["iv"] = (result, len(endog_idx), z.shape[1])
    return i._cache["iv"]


def _dwh(i: TestInputs) -> dict:
    result, _, _ = _iv_fit(i)
    t = result.wu_hausman()
    return _res(t.stat, t.pval, _p_problem(float(t.pval)), suggest=["iv"] if t.pval < ALPHA else ["ols"])


def _weak(i: TestInputs) -> dict:
    result, _, _ = _iv_fit(i)
    f = float(np.min(result.first_stage.diagnostics["f.stat"]))
    return _res(f, None, bool(f < 10), details=[("tst.rule", 10)])


def _sargan(i: TestInputs) -> dict:
    result, n_endog, n_inst = _iv_fit(i)
    if n_inst <= n_endog:
        raise Unavailable("tst.justIdentified")
    t = result.sargan
    return _res(t.stat, t.pval, _p_problem(float(t.pval)), details=[("df", int(t.df))])


# ---------------------------------------------------------------- count outcomes

def _count_model(i: TestInputs):
    i.numeric_y()
    mat = i.matrix()
    y = mat["y"]
    if np.any(y < 0) or np.any(np.mod(y, 1) != 0):
        raise Unavailable("tst.needCount")
    Xc, _ = scaled_design(mat["X"])
    fit = sm.GLM(y, Xc, family=sm.families.Poisson()).fit()
    return y, np.asarray(fit.mu)


def _overdispersion(i: TestInputs) -> dict:
    y, mu = _count_model(i)
    aux = sm.OLS(((y - mu) ** 2 - y) / mu, mu).fit()
    t = float(aux.tvalues[0])
    p = float(stats.norm.sf(t))
    return _res(t, p, _p_problem(p), details=[("tst.ratio", float(np.sum((y - mu) ** 2 / mu) / (len(y) - 1)))], suggest=["negbin"])


def _zero_inflation(i: TestInputs) -> dict:
    y, mu = _count_model(i)
    p0 = np.exp(-mu)
    observed = float(np.sum(y == 0))
    expected = float(np.sum(p0))
    var = float(np.sum(p0 * (1 - p0)))
    z = (observed - expected) / np.sqrt(var) if var > 0 else 0.0
    p = float(stats.norm.sf(z))
    return _res(z, p, _p_problem(p), details=[("tst.observedZeros", observed), ("tst.expectedZeros", expected)], suggest=["zip", "zinb"])


# ---------------------------------------------------------------- binary outcomes

def _hosmer(i: TestInputs) -> dict:
    if i.y is None or i.y.type != "binary":
        raise Unavailable("tst.needBinary")
    mat = i.matrix()
    y = mat["y"]
    Xc, _ = scaled_design(mat["X"])
    prob = np.asarray(sm.Logit(y, Xc).fit(disp=0, maxiter=200).predict())
    groups = 10
    order = np.argsort(prob)
    chunks = np.array_split(order, groups)
    chi = 0.0
    for idx in chunks:
        n, obs, exp = len(idx), y[idx].sum(), prob[idx].sum()
        denom = exp * (1 - exp / n)
        if denom > 0:
            chi += (obs - exp) ** 2 / denom
    p = float(stats.chi2.sf(chi, groups - 2))
    return _res(chi, p, _p_problem(p), details=[("df", groups - 2)], suggest=["probit"])


# ---------------------------------------------------------------- equal variances across groups

def _group_samples(i: TestInputs) -> tuple[str, list[np.ndarray]]:
    y = i.numeric_y()
    cats = [c for c in (i.ds.column(n) for n in i.xs) if c and c.is_categorical]
    if not cats:
        raise Unavailable("tst.needCategorical")
    g = cats[0]
    labels = i.ds.categories[g.name]
    values = i.ds.numeric[y.name]
    samples = []
    for level in g.levels:
        s = values[(labels == level) & np.isfinite(values)]
        if len(s) >= 3:
            samples.append(s)
    if len(samples) < 2:
        raise Unavailable("tst.needGroups")
    return g.name, samples


def _levene(i: TestInputs) -> dict:
    name, samples = _group_samples(i)
    w, p = stats.levene(*samples, center="median")
    return _res(w, p, _p_problem(p), details=[("tst.groupedBy", name), ("tst.groups", len(samples))], suggest=["ols:robust", "wls"])


def _bartlett(i: TestInputs) -> dict:
    name, samples = _group_samples(i)
    s, p = stats.bartlett(*samples)
    return _res(s, p, _p_problem(p), details=[("tst.groupedBy", name), ("tst.groups", len(samples))], suggest=["ols:robust", "wls"])


def _chow(i: TestInputs) -> dict:
    o = i.ols()
    n, k = o["n"], o["k"]
    half = n // 2
    if half <= k + 1 or n - half <= k + 1:
        raise Unavailable("tst.fewRows", n=n)
    X, y = o["X"], o["y"]

    def rss(a, b):
        beta = np.linalg.lstsq(X[a:b], y[a:b], rcond=None)[0]
        resid = y[a:b] - X[a:b] @ beta
        return float(resid @ resid)

    pooled, first, second = rss(0, n), rss(0, half), rss(half, n)
    f = ((pooled - first - second) / k) / ((first + second) / (n - 2 * k))
    p = float(stats.f.sf(f, k, n - 2 * k))
    return _res(f, p, _p_problem(p), details=[("tst.breakAfter", half), ("df", f"{k}, {n - 2 * k}")])


def _cusum(i: TestInputs) -> dict:
    o = i.ols()
    stat, p, _ = breaks_cusumolsresid(o["resid"], ddof=o["k"])
    return _res(stat, p, _p_problem(p), details=[("tst.lags", 0)][:0])


def _vuong(i: TestInputs) -> dict:
    from statsmodels.discrete.count_model import ZeroInflatedPoisson

    y, _ = _count_model(i)
    mat = i.matrix()
    Xc, _ = scaled_design(mat["X"])
    poisson = sm.Poisson(y, Xc).fit(disp=0, maxiter=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zip_fit = ZeroInflatedPoisson(y, Xc, exog_infl=np.ones((len(y), 1)), inflation="logit").fit(method="bfgs", maxiter=3000, disp=0)
    if not np.isfinite(zip_fit.llf):
        raise Unavailable("tst.noConverge")
    m = zip_fit.model.loglikeobs(zip_fit.params) - poisson.model.loglikeobs(poisson.params)
    sd = float(np.std(m, ddof=1))
    if sd == 0:
        raise Unavailable("tst.noVariation")
    v = float(np.sqrt(len(m)) * np.mean(m) / sd)
    p = float(stats.norm.sf(v))
    return _res(v, p, _p_problem(p), details=[("tst.llZip", float(zip_fit.llf)), ("tst.llPoisson", float(poisson.llf))], suggest=["zip", "zinb"])


TESTS: list[TestDef] = [
    TestDef("bp", "heteroskedasticity", "model", _bp), TestDef("white", "heteroskedasticity", "model", _white),
    TestDef("gq", "heteroskedasticity", "model", _gq), TestDef("levene", "heteroskedasticity", "groups", _levene),
    TestDef("bartlett", "heteroskedasticity", "groups", _bartlett),
    TestDef("jb", "normality", "model", _jb), TestDef("shapiro", "normality", "model", _shapiro),
    TestDef("dagostino", "normality", "series", _dagostino), TestDef("cook", "normality", "model", _cook),
    TestDef("dw", "autocorrelation", "model", _dw), TestDef("bg", "autocorrelation", "model", _bg), TestDef("ljung", "autocorrelation", "model", _ljung),
    TestDef("reset", "specification", "model", _reset), TestDef("chow", "specification", "model", _chow), TestDef("cusum", "specification", "model", _cusum),
    TestDef("vif", "collinearity", "model", _vif),
    TestDef("adf", "stationarity", "series", _adf), TestDef("kpss", "stationarity", "series", _kpss),
    TestDef("coint", "stationarity", "pair", _coint), TestDef("granger", "stationarity", "pair", _granger),
    TestDef("hausman", "panel", "panel", _hausman), TestDef("poolability", "panel", "panel", _poolability),
    TestDef("dwh", "endogeneity", "iv", _dwh), TestDef("weak", "endogeneity", "iv", _weak), TestDef("sargan", "endogeneity", "iv", _sargan),
    TestDef("overdispersion", "count", "count", _overdispersion), TestDef("zeroinfl", "count", "count", _zero_inflation), TestDef("vuong", "count", "count", _vuong),
    TestDef("hosmer", "binary", "binary", _hosmer),
]
BY_ID = {t.id: t for t in TESTS}


# Mathematical specification of every test: (statistic, null distribution, decision rule). Language-neutral on purpose.
P_RULE = "p < α  ⇒  reject H₀"
SPEC: dict[str, tuple[str, str, str]] = {
    "bp": ("LM = n·R²_aux,   eᵢ² = γ₀ + γ′xᵢ + vᵢ   (Koenker form)", "χ²(k)", P_RULE),
    "white": ("LM = n·R²_aux,   eᵢ² on xᵢ, xᵢ², xᵢxⱼ", "χ²(q)", P_RULE),
    "gq": ("F = RSS₂ / RSS₁   (observations sorted by x, middle third dropped)", "F(d₁, d₂)", P_RULE),
    "levene": ("W = (N−k)/(k−1) · Σⱼ nⱼ(Z̄ⱼ − Z̄)² / ΣⱼΣᵢ(Zᵢⱼ − Z̄ⱼ)²,   Zᵢⱼ = |yᵢⱼ − median(yⱼ)|", "F(k−1, N−k)", P_RULE),
    "bartlett": ("χ² = [(N−k)·ln s²_p − Σⱼ(nⱼ−1)·ln s²ⱼ] / C,   C = 1 + [Σⱼ 1/(nⱼ−1) − 1/(N−k)] / [3(k−1)]", "χ²(k−1)", P_RULE),
    "jb": ("JB = (n/6)·[ S² + (K − 3)² / 4 ],   S = skewness, K = kurtosis of the residuals", "χ²(2)", P_RULE),
    "shapiro": ("W = ( Σᵢ aᵢ·e₍ᵢ₎ )² / Σᵢ (eᵢ − ē)²", "Royston approximation", P_RULE),
    "dagostino": ("K² = Z²(S) + Z²(K),   Z(·) = normalised skewness and kurtosis", "χ²(2)", P_RULE),
    "cook": ("Dᵢ = eᵢ²·hᵢᵢ / [ k·s²·(1 − hᵢᵢ)² ]", "—", "max Dᵢ > 0.5  or  more than 10 % of rows with Dᵢ > 4/n"),
    "dw": ("DW = Σₜ(eₜ − eₜ₋₁)² / Σₜ eₜ²  ≈  2(1 − ρ̂)", "tables (dL, dU)", "DW < 1.5  or  DW > 2.5"),
    "bg": ("LM = n·R²_aux,   eₜ on xₜ, eₜ₋₁, …, eₜ₋ₚ   (p = 2)", "χ²(p)", P_RULE),
    "ljung": ("Q = n(n+2)·Σₖ₌₁ʰ ρ̂ₖ² / (n−k)", "χ²(h)", P_RULE),
    "reset": ("F = [(RSS_r − RSS_u)/q] / [RSS_u/(n−k−q)],   ŷ², ŷ³ added to the model", "F(q, n−k−q)", P_RULE),
    "vif": ("VIFⱼ = 1 / (1 − R²ⱼ),   R²ⱼ = R² of xⱼ on the other predictors", "—", "max VIFⱼ > 10"),
    "adf": ("Δyₜ = α + βt + γ·yₜ₋₁ + Σᵢ δᵢ·Δyₜ₋ᵢ + εₜ,   τ = γ̂ / se(γ̂)   (lags chosen by AIC)", "Dickey–Fuller (MacKinnon p)", P_RULE + "   (H₀: unit root)"),
    "kpss": ("η = Σₜ Sₜ² / ( n²·σ̂²_lr ),   Sₜ = Σᵢ≤ₜ eᵢ", "Kwiatkowski et al. table", P_RULE + "   (H₀: stationary)"),
    "coint": ("y = α + β·x + u;  ADF test on the residuals û", "Engle–Granger (MacKinnon p)", P_RULE + "   (H₀: no cointegration)"),
    "granger": ("F = [(RSS_r − RSS_u)/p] / [RSS_u/(n − 2p − 1)],   p = 2 lags of x added to the AR model of y", "F(p, n−2p−1)", P_RULE),
    "hausman": ("H = (β̂_FE − β̂_RE)′ · [V̂_FE − V̂_RE]⁻¹ · (β̂_FE − β̂_RE)", "χ²(k)", P_RULE),
    "poolability": ("F = [(RSS_pooled − RSS_FE)/(N−1)] / [RSS_FE/(NT − N − k)]", "F(N−1, NT−N−k)", P_RULE),
    "dwh": ("Wu–Hausman: add the first-stage residuals v̂ to the structural equation and test δ = 0", "F(r, n−k−r)", P_RULE),
    "weak": ("F = joint F test of the excluded instruments in the first-stage regression", "F(m, n−k−m)", "F < 10  ⇒  weak instruments"),
    "sargan": ("J = n·R²   (2SLS residuals û regressed on all exogenous variables and instruments)", "χ²(m − r)", P_RULE),
    "chow": ("F = [(RSS_p − RSS₁ − RSS₂)/k] / [(RSS₁ + RSS₂)/(n − 2k)],   break after the middle observation of the (time-ordered) sample", "F(k, n−2k)", P_RULE),
    "cusum": ("Sₙ = max_t |W(t)| / σ̂√n,   W(t) = Σ_{i≤t} eᵢ   (CUSUM of OLS residuals)", "Brownian-bridge sup distribution (Ploberger–Krämer)", P_RULE),
    "vuong": ("V = √n · mean(mᵢ) / sd(mᵢ),   mᵢ = ln f_ZIP(yᵢ) − ln f_Poisson(yᵢ)", "N(0, 1), one-sided (raw statistic)", P_RULE + "   (V > 1.645 favours ZIP)"),
    "overdispersion": ("[(yᵢ − μ̂ᵢ)² − yᵢ] / μ̂ᵢ = α·μ̂ᵢ + uᵢ,   t = α̂ / se(α̂)   (H₁: Var(y) = μ + αμ²)", "N(0, 1), one-sided", P_RULE),
    "zeroinfl": ("z = ( n₀ − Σᵢ e^(−μ̂ᵢ) ) / √[ Σᵢ e^(−μ̂ᵢ)(1 − e^(−μ̂ᵢ)) ]", "N(0, 1), one-sided", P_RULE),
    "hosmer": ("Ĉ = Σ_g (O_g − n_g·π̄_g)² / [ n_g·π̄_g·(1 − π̄_g) ],   g = 10 risk groups", "χ²(g − 2)", P_RULE),
}
