# Amarnama (آمارنما)

Browser-based econometrics workbench. Open an Excel/CSV file and get automatic variable typing, relationship tests,
twelve regression methods with diagnostics, model comparison, and exports (Excel, CSV, LaTeX, Markdown, text, HTML report).
Bilingual: Persian (RTL, Vazirmatn) and English (LTR). Everything runs in the browser; data never leaves the machine.

## Running it

Any static web server works; there is no backend.

```bash
python3 -m http.server 8000      # then open http://localhost:8000/index.html  (ES modules, for development)
python3 build.py                 # writes dist/amarnama.html: one self-contained file for hosting
```

### Deploying on a server

1. `python3 build.py`
2. Upload `dist/amarnama.html` (rename to `index.html` if you like) to any static host: nginx, Apache, S3, Netlify, GitHub Pages.
3. Optional: self-host SheetJS instead of the CDN. Download `xlsx.full.min.js` (0.18.5), place it next to the page and change
   the `<script src>` in `index.html` before building. `tools/vendor/` holds a copy used for offline checks.
4. Settings live in `src/js/config.js`:
   - `downloads: 'auto'` offers file downloads when the app is a normal page and hides them inside sandboxed frames
     (where browsers block downloads). Use `true`/`false` to force.
   - `asyncRowLimit`: above this many rows, models are estimated after a "computing" state is shown.

## What it does

| Area | Details |
|---|---|
| Data | xlsx/xls/ods/csv, Persian digits, type detection (numeric, ordinal, binary, categorical, ID, date, text), manual type override, Excel download of the data |
| Relationships | Pearson/Spearman, Welch t-test, one-way ANOVA, χ² with Cramér's V — chosen automatically from the variable types |
| Regression | OLS (incl. linear probability model), quantile, fixed effects (panel), 2SLS, lasso, ridge, logit, probit, Poisson, negative binomial, ordered logit, multinomial logit |
| Inference | conventional, robust (HC1 / sandwich) and cluster-robust (CR1) standard errors; squared and interaction terms; log outcome |
| Diagnostics | VIF, Breusch–Pagan, Jarque–Bera, outliers, AIC/BIC, joint Wald tests for categorical variables, weak-instrument F, Sargan, overdispersion, separation |
| Output | plain-language summary → coefficient table → specialist section; esttab-style model comparison; exports of every table and a full HTML report |

## Layout

```
src/
  js/
    app.js            entry: boot, routing, data-action handlers
    config.js         deployment settings
    state.js          single state object
    i18n/             t(), fa.js, en.js (all UI text)
    lib/              formatting, HTML helpers, downloads, seeded RNG
    data/             column typing, dataset, sample data, file reading (SheetJS)
    stats/            distributions, linear algebra, OLS, GLM, ordinal/multinomial, quantile, fixed effects,
                      IV/2SLS, lasso/ridge, pair tests; model.js is the single fitModel() entry point
    analysis/         on-demand findings and suggested models
    export/           table specs + renderers (xlsx, csv, LaTeX, Markdown, text, HTML) and the HTML report
    charts/           SVG charts
    ui/               components, shell, sidebar, report pieces, export panel, pages/
  styles/             tokens (Apple HIG palette), base, layout, components
index.html            development page (ES modules)
build.py              bundles everything into dist/amarnama.html (+ dist/preview.html for offline checks)
tools/dev.html        ES-module page without network dependencies, for local testing
```

## Conventions

- Pages are pure functions of `state` returning HTML strings; handlers in `app.js` change state and call `render()`.
- Interactive elements use `data-action="name"` (+ `data-*` params). Add a handler to `actions` in `app.js`.
- Every user-visible string goes through `t('key')`; add the key to both `fa.js` and `en.js`. Exports use English labels.
- Regression methods are registered in `stats/methods.js`; `stats/model.js` runs them and returns one result shape
  (`rows`, `fit`, `seType`, `warnings`, `checks`, `jointTests`).
- Tables for export are described once as a spec (`export/model-tables.js`) and rendered by `export/tables.js`.
- Bundler rules: single-line imports, named exports only, unique top-level names across modules.
