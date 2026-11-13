# Amarnama · آمارنما

A friendly, Stata-like econometrics web app. Upload an Excel file. Amarnama types every column, shows data quality and descriptive statistics, finds the strongest relationships and suggests models. It estimates 37 regression methods, runs 29 diagnostic tests and explains the results in Persian or English, from a plain-language summary down to specialist diagnostics. Coefficient tables export to Excel, CSV, LaTeX, Markdown or a full HTML report.

## Stack

| Layer | Tools |
|---|---|
| Web | FastAPI, Jinja2 templates, HTMX, custom CSS design system (Kaggle-like light theme with a dark mode, green palette, tokens in `static/css/tokens.css`) |
| Data | pandas, numpy, pyarrow (each cleaned sheet is a Parquet file on the `datasets` volume) |
| Statistics | statsmodels, linearmodels, scikit-learn, scipy |
| Storage | PostgreSQL (users, projects, dataset metadata, saved models), SQLAlchemy 2 async, Alembic |
| Cache and jobs | Redis (results cache, Celery broker and backend), Celery worker (imports, overview, large models) |
| Serving | Docker Compose: `postgres`, `redis`, `migrate` (one-shot), `web`, `worker` |

## Run it

```bash
make up
```

This copies `.env.example` to `.env` on first run, builds the image, applies migrations and starts everything. Open http://localhost:8000. Set a real `SECRET_KEY` in `.env` before deploying.

```bash
make logs
```

```bash
make test
```

Other targets: `make down`, `make migrate`, `make makemigrations m="add x"`, `make shell`, `make lint`. Run `make` with no target to list them.

The first build resolves dependencies with Poetry. Commit the generated `poetry.lock` for reproducible builds.

## How it works

1. **Guest session.** No sign-in. The first visit creates a private, temporary guest account tied to the browser session. Nothing is kept: a guest and all their files are deleted after `GUEST_TTL_MINUTES` of inactivity (a background loop in the web process runs every `GUEST_CLEANUP_MINUTES`), or at once with the "End session and erase data" button. Set `AUTH_ENABLED=true` to switch to username/password accounts whose projects are saved.
2. **Upload.** Drop a file on the start page (or try the sample data). The file is saved and the worker parses it (choosing a sheet if there are several), cleans it with pandas and stores it as Parquet. A hidden project holds it. The page shows a skeleton while it works.
3. **Preparation.** The worker computes the overview once per dataset version: quality notes, standout relationships and suggested models. A progress screen shows until it is ready, then every page opens immediately.
4. **Workspace tabs.**
   - **Overview:** stats, suggested models, standout relationships, data quality, and descriptive statistics ("Table 1") with export.
   - **Descriptive statistics:** correlation, Welch t / ANOVA or χ², chosen from the two variable types, with a chart.
   - **Tests:** 29 statistical tests (heteroskedasticity, normality, autocorrelation, specification and structural breaks, collinearity, stationarity, panel, endogeneity, count and binary models). Each shows H0/H1, the formula, the null distribution, the decision rule, the result and what it means for the choice of model; results carry over to the Regression tab, which recommends methods from them (see `docs/advisor-procedure.md`).
   - **Regression:** outcome chooser, then settings and results in independent scroll panes. The results come in three levels, and saved models can be compared side by side.
   - **Data:** search and Excel download.
   - **Variables sidebar:** dockable or floating. It shows each column's profile and lets you correct its type or flip the positive level of a binary column. Any change bumps the dataset version, which invalidates the caches.

The model specification lives in the URL query string, so every result is linkable and cached in Redis by `(dataset, version, spec)`. Small datasets (≤ `ASYNC_ROW_LIMIT` rows) are fitted in the request. Larger ones are fitted by the worker while the page polls.

### Regression methods

Linear: OLS (robust errors by default from 50 observations), WLS, Newey–West OLS, GLS with AR(1) errors, robust (Huber) and quantile regression. GLMs with a log link (Gaussian, Gamma, inverse Gaussian), fractional logit, beta regression, Tobit. Panel: fixed, random and between effects, first differences. Instrumental variables: 2SLS, LIML, GMM. Penalized: lasso, ridge, elastic net. Counts: Poisson, negative binomial, generalized Poisson, ZIP, ZINB. Binary: logit, probit, complementary log-log. Ordered logit/probit, multinomial logit. Time series: ARIMA with regressors, VAR, ARDL and the error-correction form with the bounds test.

Options: robust or clustered errors, a time variable (numbers, dates and Jalali dates; rows are sorted by it), sampling weights (OLS, logit, probit, Poisson), a log outcome, squared terms, an interaction, τ, the entity, endogenous variables and instruments. After estimation: Wald tests on coefficients, predictions with intervals, likelihood-ratio comparison of saved models, "honest intervals" (a bootstrap of the whole advisor workflow, run by the worker) and a **reproducible bundle** (the exact data plus a standalone Python script with the equivalent Stata command in a comment).

### Verification and research material

* `tests/`: unit and integration tests (`make test`), including `tests/test_reference.py`, which compares the estimators with NIST certified values and independent implementations (`docs/validation.md` is generated from it).
* `docs/advisor-procedure.md`: the written decision procedure of the method advisor, checked against the code by a test.
* `research/`: a Monte Carlo framework for evaluating the advisor workflow (`python -m research.run`, see its docstring), the protocol and tools for a practice audit, and a worked example.
* `docs/CHANGELOG-research.md`: what was done, how it was verified and what was not.

## Layout

```
app/
  core/         settings, database, security, cache, celery, i18n, templates, formatting
  users/        model · schemas · repository · services · views   (auth)
  projects/     model · schemas · repository · services · views
  datasets/     model · repository · cleaning · typing · loader · sample · tasks · services · views
  analysis/     descriptives · pairs · insights (overview) · context · views
  regression/   methods · spec · design · diagnostics · estimators/ · engine · presenter · tasks · services · views
  charts/       server-side SVG charts
  exports/      table specs and renderers (xlsx/csv/latex/markdown/text), report
  templates/    base, landing, auth/, projects/, workspace/, partials/ (HTMX fragments), report/
  static/       css/ (tokens, base, components, layout, landing), js/app.js, img/
  i18n/         fa.json, en.json
alembic/        async env + versioned migrations
tests/          typing, spec, engine vs statsmodels, presenter/exports, i18n/templates, HTTP smoke tests
legacy/         the previous browser-only version, kept as a feature reference
```

Each module follows the same flow: `views` (HTTP + templates) → `services` (use cases) → `repository` (SQLAlchemy queries) → `models`. Statistics code is pure and has no web or database dependencies. Results are language-neutral (message keys plus parameters) and are translated only when a page renders, so cached results serve both languages.

## Migrations

Models declare a naming convention, so constraint names are stable. After changing a model:

```bash
make makemigrations m="describe the change"
```

Review the generated file in `alembic/versions/`, then run `make migrate`.
