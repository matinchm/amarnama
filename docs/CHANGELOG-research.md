# Research roadmap: what was done, how it was verified, and what was not

Work follows `docs/research-roadmap-prompt.md`. Nothing here is committed or pushed; the owner reviews first.

## Code review of the existing structure (before phase 1)

* Panel "time" was `cumcount` within entity, computed in three places (`fit_fixed_effects`, `extra._panel_input`,
  `TestInputs.panel`). Now one helper, `app/regression/panel.py::structure`.
* A year column such as `YEAR` (unique, sequential integers) was typed as an **ID** and silently left out of regressions
  (found by the Longley validation: intercept off by a factor of 38). `_TIME_NAME` now keeps year / period / trend columns numeric.
* The collinearity detector dropped strongly (but not perfectly) collinear columns (cut-off 1e-8 relative); Longley and polynomial terms
  lost variables. The cut-off is now 1e-11 on the smallest singular value, i.e. only exact collinearity is removed.
* `engine.py` import order and the `RUNNERS` table were tidied; `fit_model` takes an optional `keep` dict for the export.

## Phase 1: explicit time and panel structure (done)

* `time` in `ModelSpec`, in the regression form and in the Tests tab. `app/datasets/timeaxis.py`: numbers, dates, **Jalali** text dates
  (`1402/03/15`, `1402-03`, Persian digits), converted to one sortable axis; verified against known Jalali/Gregorian pairs.
* Rows are sorted by (entity, time) before every panel model and every order-dependent test; duplicate periods are an error; unbalanced
  panels are reported. Order-dependent methods warn when no time variable is given.
* New estimators (no "coming soon" entries remain): ARIMA with regressors (AIC-selected or fixed order), VAR (equation for y, Granger block tests,
  stability), ARDL and the unrestricted ECM with the Pesaran-Shin-Smith bounds test.
* Verified: shuffled panels/series give identical FE/RE/BE/FD/Hausman/DW/ARIMA results to the sorted ones; simulated truths recovered
  (`tests/test_time.py`, `tests/test_timeseries.py`).

## Phase 2: reproducibility (done)

* "Reproducible bundle (.zip)" on the results pane: exact analysis data + a standalone `reproduce.py` with the Stata equivalent in a comment,
  for OLS (classical, robust, cluster, HAC), WLS, robust regression, quantile, FE, RE, 2SLS, logit, probit, cloglog, Poisson, NB2, Tobit.
  Every generated script is executed in the tests and must match the app to 1e-5 (1e-3 for optimiser-based models).
* Decision log stored with every saved model and printed in the report ("How this specification was chosen").
* Not covered by the bundle: penalized, count extras (ZIP/ZINB/generalized Poisson), GLMs with log link, beta/fractional, time-series models,
  between/first-difference, LIML/GMM, ordered/multinomial models. The button is hidden for them.

## Phase 3: external validation (done)

* `tests/reference/cases.py`, `tests/test_reference.py`, generated `docs/validation.md`. NIST Longley and Wampler 1/2 certified values
  (agreement 9.3 to 12.4 digits), and independent numpy/scipy implementations of the sandwich estimators, the within estimator, 2SLS,
  Newton-Raphson logit/probit, IRLS Poisson, median regression by linear programming and Tobit by direct maximisation.
* Not compared to Stata/R output directly: no Stata or R was available. Published textbook tables (Wooldridge, Greene) are not included.

## Phase 4: honest advisor (done)

* `docs/advisor-procedure.md` is generated from code and checked by a test; the advisor has a version (now 1.1) stored in every decision log.
* Pretest disclosure under every recommendation; Holm-adjusted p-values and a false-alarm note when all tests are run.
* **Default change:** OLS uses robust (HC1) standard errors from 50 observations unless the user chooses classical. Saved links keep working;
  `robust=0` means classical.

## Phase 5: Monte Carlo framework (done; full study not run)

* `research/`: 8 DGP families (23 parameter sets) x n in {30, 100, 500, 2000}, strategies S1-S5 (+S6), parallel runner, tables (Markdown and LaTeX) and figures.
* Only pilots were run (20 replications, a few cells, about one minute). The full study (1000 replications, about 92,000 replications of five
  strategies) needs an estimated 2 to 4 hours; with `--b6` (S6) it is much longer. Pilot numbers are not results.

## Phase 6: workflow bootstrap (done)

* `app/regression/workflow_boot.py` (cases / moving blocks / whole units), a Celery task, and "Honest intervals" on the results pane.
* A bug found by the worked example: resampled data re-typed a numeric outcome as ordinal; types are now fixed to the original data.
* The method is a heuristic; the UI says so. No theoretical coverage claim is made.

## Phase 7: audit and illustration (protocol and tools done; coding not done)

* `research/audit/`: protocol, coding sheet, summary script. The owner (or a research assistant) must code about 100 papers.
* `research/illustration/`: one-command worked example on the public Longley series (n = 16). `output.md` is its generated output.

## Verification

* All tests pass in the test image (see the final count in the session report). The Tests tab, regression form and results were checked in a browser on
  the sample dataset; the honest-intervals panel was checked with a worker running the current code.
* Not verified: behaviour on very large datasets for the new time-series estimators; Persian layout of every new card.
