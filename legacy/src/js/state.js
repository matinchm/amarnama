/**
 * Application state. Columns are referenced by name (not object) so that selections survive
 * when a column is rebuilt after the user changes its type.
 */
import { isUsable } from './data/columns.js';

const emptyRegression = () => ({
  y: null,
  xs: new Set(),
  method: null,                 // null = recommended method for the outcome type
  runKey: null,                 // specification the user explicitly asked to run (advanced methods)
  log: false,
  robust: false,
  tau: 0.5,
  entity: null,                 // fixed effects: ID column
  cluster: null,                // OLS: cluster standard errors by this column
  endogenous: new Set(),        // IV: predictors treated as endogenous
  instruments: new Set(),       // IV: excluded instruments
  squares: new Set(),           // numeric predictors that also get a squared term
  interaction: { a: null, b: null },
  search: '',                   // filter text for the predictor chips
});

export const state = {
  dataset: null,
  workbook: null,
  fileName: '',
  sheet: '',
  tab: 'overview',
  pair: { a: null, b: null },
  regression: emptyRegression(),
  savedModels: [],              // snapshots for the comparison table
  modelCounter: 0,              // numbering of saved models (stays unique after removals)
  selectedVariable: null,
  toolWindow: { open: true, floating: false, rect: { left: 90, top: 110, width: 340, height: 520 } },
  search: '',
  workflowDismissed: false,
  exportTarget: null,           // which table's export panel is open: 'model' | 'comparison' | null
  exportFormat: 'xlsx',
  lastModel: null,
};

export const resetRegression = () => { state.regression = emptyRegression(); };
export const columnNamed = (name) => state.dataset.columns.find((c) => c.name === name);
export const usableColumns = () => state.dataset.columns.filter(isUsable);
