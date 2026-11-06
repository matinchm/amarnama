# Amarnama · آمارنما

A friendly, Stata-like econometrics web app. Upload an Excel file. Amarnama types every column, shows data quality and descriptive statistics, finds the strongest relationships and suggests models. It estimates 12 regression methods and explains the results in Persian or English, from a plain-language summary down to specialist diagnostics. Coefficient tables export to Excel, CSV, LaTeX, Markdown or a full HTML report.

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
   - **Relationships:** correlation, Welch t / ANOVA or χ², chosen from the two variable types, with a chart.
   - **Regression:** outcome chooser, then settings and results in independent scroll panes. The results come in three levels, and saved models can be compared side by side.
   - **Data:** search and Excel download.
   - **Variables sidebar:** dockable or floating. It shows each column's profile and lets you correct its type or flip the positive level of a binary column. Any change bumps the dataset version, which invalidates the caches.

The model specification lives in the URL query string, so every result is linkable and cached in Redis by `(dataset, version, spec)`. Small datasets (≤ `ASYNC_ROW_LIMIT` rows) are fitted in the request. Larger ones are fitted by the worker while the page polls.

### Regression methods

OLS (including the linear probability model, which always uses robust errors), quantile, fixed effects (panel), IV / 2SLS, lasso, ridge, Poisson, negative binomial, logit, probit, ordered logit, multinomial logit. Options: robust (HC1) or clustered errors, a log outcome, squared terms, an interaction, τ, the entity, and the endogenous variables and instruments. Output includes joint Wald tests for categorical predictors, AIC/BIC, VIF, Breusch–Pagan, Jarque–Bera, outlier and sample-size checks, ROC/AUC, marginal effects and odds / incidence-rate ratios.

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
