/** Shared helper that turns an estimate and its standard error into a coefficient-table row. */
import { normalP, tCritical, tP } from './distributions.js';

const Z_95 = 1.959964;

/**
 * @param {number|null} df  degrees of freedom for t-based inference; null → normal (z) inference
 * @returns a function `(spec) => row` where spec = { name, meta?, b, se, sdX?, sdY? }
 *   `sb`, `slo`, `shi` are the standardized effect (b·sd(x)/sd(y)) so predictors on different scales can be compared.
 */
export function rowBuilder(df) {
  const crit = df ? tCritical(df) : Z_95;
  return ({ name, meta = null, b, se, group = null, sdX = 0, sdY = 1 }) => {
    const stat = b / se;
    const row = { name, meta, group, b, se, stat, p: df ? tP(stat, df) : normalP(stat), lo: b - crit * se, hi: b + crit * se };
    if (meta) {
      const f = sdX / sdY;
      row.sb = b * f; row.slo = row.lo * f; row.shi = row.hi * f;
    }
    return row;
  };
}
