# Amarnama — research roadmap prompt

> Hand this whole file to the implementing model as its first message. It is written in English because it is an
> engineering specification; the product itself stays bilingual (Persian first). Sections marked **DECISION** were made by
> the project owner and the designing model and must not be re-litigated by the implementer.

---

## 0. What you are working on

**Amarnama (آمارنما)** is an open-source, bilingual (fa/en, RTL-first) econometrics workbench: FastAPI + Jinja2 + HTMX
server-rendered pages, statsmodels / linearmodels / scikit-learn engine, Postgres + Redis + Celery, Docker Compose.
Repository: `https://github.com/matinchm/amarnama`, branch `main`. Working directory on the owner's machine:
`/Users/matin/Documents/amarnama`.

Its differentiator is **not** the estimators. It is an *assumption-first workflow*: the user runs diagnostic tests on a
dedicated Tests tab, the Regression tab recommends estimators from (a) quick background diagnostics and (b) tests the
user already ran, and every result is explained in plain language. The research goal is to turn that workflow into
something that can be *evaluated scientifically*, and to make the software citable and reproducible.

### Current state (read the code before changing anything)

| Area | Where | Status |
|---|---|---|
| Variable typing (numeric/ordinal/binary/categorical/date/id) | `app/datasets/typing.py` | works; Persian digits, thousands separators |
| Descriptives + two-variable tests | `app/analysis/` | works |
| Tests tab: 26 tests, each with H0/H1, formula, null distribution, decision rule | `app/hypothesis/{catalog,inputs,runner,views}.py`, `app/templates/partials/test*.html` | works; results cached 24 h in Redis |
| Regression: 33 estimators in groups, 15 listed as "coming soon" (disabled) | `app/regression/{methods,engine,advisor,presenter,views}.py`, `app/regression/estimators/*.py` | works |
| Advisor: rule-based recommendation from bp/white/jb/cook/vif (or overdispersion/zero-inflation for counts) + stored user tests (dw/bg/hausman/dwh) | `app/regression/advisor.py` | works, **but is a pretest estimator with no bias warning** |
| Exports (xlsx/csv/html report), saved-model comparison | `app/exports/` | works |
| Tests: 91 pytest tests, run inside Docker | `tests/` | all pass |

Known weaknesses the owner already accepts as true:

1. **No explicit time variable.** Time-series tests assume rows are in time order; panel "time" is the order of
   appearance within an entity (`cumcount`). Wrong for unbalanced or unsorted panels.
2. **Pretest bias is hidden.** Choosing WLS vs OLS from a Breusch–Pagan result changes the sampling distribution of the
   reported standard errors (Judge & Bock 1978; Leeb & Pötscher 2005). Nothing in the UI says so.
3. **Multiple testing.** "Run all tests" runs 26 tests at α = 0.05 with no correction or disclosure.
4. **No post-estimation**: no marginal effects for most models, no prediction with intervals, no Wald tests on
   coefficient combinations, no LR/Vuong model comparison, no structural-break tests.
5. **No reproducibility artifact**: the model lives in the URL query string; there is no exported script.
6. **Validation is circular**: engine tests compare against statsmodels, i.e. the library against itself.
7. Listwise deletion only; no survey weights; no bootstrap.

### Hard constraints — **DECISION**

- Keep every existing test green; add tests for everything you add. Run them with:
  `docker run --rm -v "$PWD/app:/srv/app" -v "$PWD/tests:/srv/tests" amarnama-test python -m pytest -q`
  (the image `amarnama-test` exists; rebuild with `make test` if dependencies change).
- Every user-facing string goes into **both** `app/i18n/fa.json` and `app/i18n/en.json` (the test
  `test_dictionaries_have_the_same_keys_and_placeholders` enforces parity). Persian is the primary language.
- Results stay language-neutral dicts with `{"key", "params"}` messages, translated at render time (see
  `app/regression/diagnostics.py::message`).
- Numerical conditioning: keep using `scaled_design` (`app/regression/estimators/common.py`) for any new estimator.
- Do not commit or push. Leave the working tree for the owner to review. Do not touch `git stash`.
- Nothing from the owner's separate data analyses (files under `~/Downloads/advertising_analysis/`) enters the repo.
- Speed is a product requirement: no page may get noticeably slower. Heavy work goes to the Celery worker
  (`app/regression/tasks.py` shows the pattern) or is capped (see `MAX_ROWS_SLOW`, `MAX_TS_ROWS` in `app/hypothesis/inputs.py`).
- Do not add "coming soon" entries. Either implement a method fully (estimator + presenter + i18n + test) or leave it out.

---

## 1. Phases, in order — **DECISION**

Work phase by phase. Finish a phase (code, tests, i18n, a short note in `docs/CHANGELOG-research.md`) before starting
the next. Phases 1–3 are prerequisites for the paper; 4–5 are the paper.

### Phase 1 — Explicit time and panel structure

Goal: every time-dependent computation uses a declared time variable, never row order.

- Add `time: str | None` to `ModelSpec` (`app/regression/spec.py`) and to the Tests tab setup (next to `entity`).
  Accept: integer years, ISO dates, **Jalali dates** (`1402/03/15`, `1402-03`), and plain period indices. Reuse the
  date detection in `app/datasets/typing.py`; add a Jalali parser (no new heavy dependency; a small converter is fine).
- Build one helper `app/regression/panel.py::panel_index(ds, entity, time) -> pd.MultiIndex` that: sorts by
  (entity, time), detects duplicates (error `err.duplicatePeriod`), reports balance (`balanced`, `n_entities`,
  `t_min/t_max`, gaps). Use it in `fit_fixed_effects`, the `extra.py` panel estimators, `inputs.panel()`, and the
  Hausman/poolability tests.
- Time-series tests (`adf`, `kpss`, `coint`, `granger`, `dw`, `bg`, `ljung`, `olshac`, `glsar`) must sort by `time`
  when given and otherwise show a visible notice `warn.rowOrderAssumed` in the result card and in the regression warnings.
- Add a **time-series group of estimators** now that time exists, fully implemented (not planned):
  `arima` (statsmodels SARIMAX with user-chosen (p,d,q), AIC grid of small orders as default), `var` (VAR with lag
  selection by AIC/BIC, Granger block tests, IRF data for a chart), `ardl`/ECM (statsmodels `ARDL` + bounds test if
  available in the installed version; otherwise ECM via two-step Engle–Granger). Each needs: estimator, presenter
  summary/key stats/interpretation, i18n `method.*`/`why.*`/`sum.*`, and tests against known series (e.g. statsmodels'
  own datasets or a simulated AR(1) with known φ).
- Remove the `PLANNED` list from `app/regression/methods.py` and the "coming soon" optgroup.

Acceptance: a deliberately shuffled balanced panel gives identical FE/RE/Hausman results to the sorted one; an
unbalanced panel runs; a Jalali-dated series parses; ADF on a shuffled random walk still fails to reject.

### Phase 2 — Reproducibility: script export and decision log

Goal: every estimate can be regenerated outside the app.

- `app/exports/script.py`: from a `ModelSpec` + dataset, emit a **standalone Python script** (pandas + statsmodels /
  linearmodels only) that reproduces the coefficient table to ≥ 1e-6 relative precision, including the design
  (dummies with the same reference level, squares, interactions, log, scaling undone), the covariance type, and any
  entity/time structure. Add a button "Download reproducible script" on the results pane and include the script in the
  HTML report.
- Also emit the **Stata equivalent** as a comment block at the top of the script (`regress y x, robust`,
  `xtreg y x, fe vce(cluster id)`, `ivregress 2sls …`, `nbreg …`, `tobit …, ll(0)`, etc.). Where no exact Stata
  equivalent exists, say so in the comment. This is documentation, not executed code.
- **Decision log**: whenever the advisor's recommendation is used, or a test result changed the method/robust flag,
  record `{test_id, stat, p, decision, timestamp}` in the saved model snapshot (`app/regression/services.py::snapshot_of`)
  and print it in the report as "How this specification was chosen". This is the audit trail the paper will need.
- Test: round-trip for at least OLS, OLS-robust, FE, IV, logit, negbin, tobit — run the generated script in the test
  image and compare to `fit_model`.

### Phase 3 — External validation against reference results

Goal: replace self-referential tests with published numbers.

- Add `tests/reference/` with small CSVs of public textbook datasets (Wooldridge `wage1`, `card`, `jtrain`;
  Greene `credit`/`healthcare` where redistributable; statsmodels/linearmodels bundled datasets are fine). Store the
  **published Stata/R coefficient and SE values** as fixtures with their source (book, table number, or Stata output line).
- Write `tests/test_reference.py` comparing Amarnama's output to those values with explicit tolerances
  (coefficients 1e-6 rel; robust SEs 1e-4; MLE models 1e-4; HAC with the same lag count).
- Generate `docs/validation.md` automatically from those tests (a table: dataset, model, parameter, published,
  Amarnama, difference). This document is an appendix of the software paper.
- Where a difference is real (different small-sample correction, different HAC kernel default), document the
  convention Amarnama follows rather than hiding it.

### Phase 4 — Make the advisor scientifically honest

Goal: the recommendation procedure is specified precisely enough to be evaluated, and its limits are disclosed.

- Write the advisor as an explicit, documented **decision procedure** in `docs/advisor-procedure.md`: inputs, the
  exact order of tests, thresholds, and outputs. The code (`advisor.py`) must follow the document, and a test must
  assert the documented rule table matches `_recommend`.
- Add a **disclosure line** under every recommendation: "This choice was made from diagnostic tests on the same
  data (a pretest procedure); reported standard errors do not account for that selection step." (fa + en).
- **Multiple testing**: on "Run all tests" show the number of tests run and, beside each p-value, the Holm-adjusted
  p within the run (`statsmodels.stats.multitest.multipletests`). The decision badge uses the raw p by default with a
  toggle to adjusted; the advisor uses raw p (document this).
- Make **always-robust SEs the default** for OLS when n ≥ 50 (Wooldridge's recommendation), and keep classical as an
  option. Update `adv.*` reasons accordingly.
- Add `rec_version` to the decision log so results from different advisor versions are distinguishable.

### Phase 5 — Monte Carlo evaluation framework (the paper's engine)

Goal: measure whether the test-driven procedure beats fixed defaults, on data where the truth is known.

Create `research/` (a top-level directory, not imported by the app) with:

- `research/dgp.py`: data-generating processes, each a function `(n, seed, **params) -> (DataFrame, truth)` where
  `truth` holds the true β and the correct estimator family. Minimum set (**DECISION**):
  1. Homoskedastic linear (control).
  2. Heteroskedastic linear, variance ∝ exp(δ·x), δ ∈ {0.3, 0.6, 1.0}.
  3. AR(1) errors, ρ ∈ {0.3, 0.6, 0.9}, sorted time.
  4. Contaminated errors: (1−ε)·N(0,1) + ε·N(0,25), ε ∈ {0.05, 0.10}.
  5. Collinear regressors: corr(x₁, x₂) ∈ {0.9, 0.99}.
  6. Endogenous regressor with instrument strength F ∈ {5, 20, 100}.
  7. Counts: Poisson vs NB2 (α ∈ {0.5, 1.5}) vs ZIP (π₀ ∈ {0.2, 0.4}).
  8. Panel: FE-consistent (corr(αᵢ, x) ≠ 0) vs RE-consistent, N ∈ {20, 100}, T ∈ {5, 20}.
  Sample sizes n ∈ {30, 100, 500, 2000}.
- `research/strategies.py`: estimation strategies to compare, all going through the real `fit_model`:
  (S1) always OLS classical; (S2) always OLS HC1; (S3) Amarnama advisor, first recommendation; (S4) Amarnama advisor
  with the user's "all tests" run (so stored dw/bg/hausman results are available); (S5) oracle (true estimator).
- `research/run.py`: R = 1000 replications per cell (configurable), fixed seeds, parallel via multiprocessing,
  results to Parquet. Metrics per cell and strategy: bias and RMSE of β̂₁, empirical coverage of the nominal 95 % CI,
  empirical size of the t-test on β₁ = true, and **selection frequencies** (which estimator S3/S4 chose).
- `research/report.py`: tables (Markdown + LaTeX) and figures (matplotlib, one PNG per DGP family) into
  `research/output/`. Also a "cost of pretesting" table: coverage(S3) − coverage(S5) by cell.
- A smoke test with R = 5 runs in CI so the framework never rots.

Report honestly: if the advisor loses to "always robust" in some cells, that is a finding, not a bug to hide.

---

## 2. Things explicitly out of scope for now — **DECISION**

Survey weights, multiple imputation, Bayesian estimators, survival models, SUR, nonlinear least squares, a scripting
language, and any UI redesign. Do not start them even if they look easy.

---

## 3. How to work

- Start by reading: `app/regression/engine.py`, `app/regression/methods.py`, `app/regression/advisor.py`,
  `app/hypothesis/catalog.py`, `app/hypothesis/inputs.py`, `tests/test_methods_extra.py`, `tests/test_hypothesis.py`.
- Before each phase, write a 10-line plan into `docs/CHANGELOG-research.md` and keep it updated with what was done,
  what was verified, and what was not.
- Verify in the browser (there is a dev container pattern: `docker run … -v "$PWD/app:/srv/app" … uvicorn --reload`
  on port 8001) for anything that changes a page. Never leave a page that 500s.
- When a formula or convention is ambiguous (HAC kernel, small-sample corrections, Jalali calendar edge cases),
  choose the statsmodels/linearmodels default, state it in the UI note and in `docs/validation.md`, and move on.
- Report at the end of every phase: files changed, tests added, measured timing of the slowest new operation, and
  the list of things you could not verify.

---

## 4. Phase 6 — Workflow bootstrap (the paper's remedy) — **DECISION**

The paper is not only an evaluation; it proposes and tests a fix. The fix is to bootstrap *the whole decision
procedure*, not just the final estimator (Efron 2014, "Estimation and accuracy after model selection").

- Implement `app/regression/workflow_boot.py::bootstrap_workflow(ds, spec, B=499, seed)`:
  for each resample b (case resampling for cross-sections; moving-block resampling with block length ⌈n^{1/3}⌉ for
  data with a `time` variable; cluster resampling by `entity` for panels):
  1. rerun exactly the advisor's documented decision procedure (Phase 4) on the resample → estimator_b, SE-type_b;
  2. fit it with `fit_model`; store β̂_b and the chosen estimator.
  Report: percentile and basic bootstrap CIs for each coefficient, the bootstrap SE, and the **selection distribution**
  (share of resamples choosing each estimator). Expose it as an option "Honest intervals (bootstrap the whole workflow)"
  on the results pane, computed in the Celery worker, cached by spec key.
- Add strategy **S6 = advisor + workflow bootstrap CI** to `research/strategies.py` and report its coverage next to
  S1–S5. The headline table of the paper is coverage(S3) vs coverage(S6) vs coverage(S2) across DGPs and n.
- Keep B configurable; the Monte Carlo uses B = 199 to stay tractable (document this).

## 5. Phase 7 — Practice audit and empirical illustration (paper sections, not app code)

- `research/audit/`: a coding sheet (CSV) for a sample of ~100 published applied papers (Iranian economics journals
  + a comparison set from an international applied journal): sample size, whether diagnostics were reported, which
  ones, whether the estimator/SE choice was conditioned on them, whether any pretest caveat was stated. Provide the
  coding protocol in `research/audit/PROTOCOL.md`. The owner fills the sheet; you write the summary script.
- `research/illustration/`: one worked example on a small annual series (n ≈ 20–30) showing the classical result, the
  advisor's choice, and the workflow-bootstrap intervals side by side.
