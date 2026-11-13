# Practice audit: how do applied papers choose their estimator?

**Question.** In applied papers, is the choice of estimator or standard-error type conditioned on diagnostic tests run on the
same data, and is the resulting pretest issue acknowledged?

## Sample

About 100 empirical papers that estimate a regression, two groups of about 50:

* **A. Iranian economics journals**, 2020 – 2025 (for example *Iranian Economic Research*, *Economic Modelling*, *Quarterly Journal of
  Applied Economic Studies in Iran*). Take the most recent issues, in order, until 50 qualifying papers are found.
* **B. A comparison set** from an international applied journal (for example *Empirical Economics*, *Applied Economics*), same years,
  same rule.

Qualifying paper: reports at least one regression estimated on observational economic data. Exclude pure theory, calibration, surveys.
Record the issue range so the sample can be reproduced. Do not select papers by their results.

## Coding

One row per paper in `coding_sheet.csv` (columns below). Two coders on a random 20 % subsample; report percent agreement and
Cohen's kappa for the yes/no variables. Resolve disagreements by discussion and keep the first-round codes for the agreement statistics.

| Column | Values | Definition |
|---|---|---|
| `paper_id` | text | journal + year + first author |
| `group` | A / B | sample group |
| `data_type` | cross-section / time series / panel / other | main estimation sample |
| `n_obs` | integer | observations in the main regression (smallest if several) |
| `estimators` | text, `;`-separated | every estimator used (OLS, FE, RE, IV, ARDL, ...) |
| `diagnostics_reported` | yes / no | any residual or specification test reported |
| `diagnostics_list` | text, `;`-separated | tests named (Breusch-Pagan, White, DW, ADF, Hausman, ...) |
| `choice_conditioned` | yes / no / unclear | the text says the estimator or SE type was chosen because of a test result |
| `conditioned_on` | text | which test(s) drove the choice |
| `robust_default` | yes / no | robust or HAC standard errors used without a stated test |
| `pretest_caveat` | yes / no | the paper states that inference after the test-based choice may be affected |
| `n_tests_reported` | integer | number of distinct diagnostic tests reported |
| `multiple_testing` | yes / no | any adjustment or acknowledgement of testing many hypotheses |
| `notes` | text | anything the coder wants to record |

`choice_conditioned = yes` requires an explicit statement ("because the Hausman test rejected, we use FE"). Do not infer it.

## Analysis (`python research/audit/summarise.py research/audit/coding_sheet.csv`)

Shares with exact (Clopper-Pearson) 95 % intervals, by group and by data type; median `n_obs`; share of papers with `n_obs < 50`;
among `choice_conditioned = yes`, share with `pretest_caveat = yes`; inter-coder agreement.
