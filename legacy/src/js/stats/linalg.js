/**
 * Small linear-algebra helpers for regression.
 * Columns are scaled by their RMS before forming X'X, which keeps the inversion stable.
 */

/** Prepend a column of ones. */
export function withIntercept(columns) {
  const n = columns[0].length;
  return [new Float64Array(n).fill(1), ...columns];
}

/** Divide each column by its root-mean-square. Returns the scaled columns and the scale factors. */
export function scaleColumns(columns) {
  const n = columns[0].length;
  const scale = columns.map((c) => {
    let q = 0;
    for (let i = 0; i < n; i++) q += c[i] * c[i];
    return Math.sqrt(q / n) || 1;
  });
  return { Z: columns.map((c, j) => c.map((v) => v / scale[j])), scale };
}

/** Z'WZ (weights optional) as a symmetric k×k matrix. */
export function gram(Z, weights = null) {
  const k = Z.length, n = Z[0].length;
  const A = Array.from({ length: k }, () => new Float64Array(k));
  for (let a = 0; a < k; a++) {
    for (let b = a; b < k; b++) {
      let q = 0;
      for (let i = 0; i < n; i++) q += (weights ? weights[i] : 1) * Z[a][i] * Z[b][i];
      A[a][b] = A[b][a] = q;
    }
  }
  return A;
}

/** Invert a symmetric positive-definite matrix (Gauss-Jordan). Returns null if singular. */
export function invertSPD(A) {
  const k = A.length;
  const M = A.map((row, i) => {
    const r = new Float64Array(2 * k);
    for (let j = 0; j < k; j++) r[j] = row[j];
    r[k + i] = 1;
    return r;
  });
  for (let j = 0; j < k; j++) {
    const pivot = M[j][j];
    if (!(pivot > 1e-11)) return null;
    for (let c = 0; c < 2 * k; c++) M[j][c] /= pivot;
    for (let i = 0; i < k; i++) {
      if (i === j || M[i][j] === 0) continue;
      const factor = M[i][j];
      for (let c = 0; c < 2 * k; c++) M[i][c] -= factor * M[j][c];
    }
  }
  return M.map((row) => row.slice(k));
}

/** Indexes (into `columns`) of predictors that are linearly dependent on earlier ones or the intercept. */
export function findDependentColumns(columns) {
  const { Z } = scaleColumns(withIntercept(columns));
  const D = gram(Z).map((row) => Array.from(row));
  const k = D.length;
  const dependent = [];
  for (let j = 0; j < k; j++) {
    if (D[j][j] < 1e-9 * (Z[j].length)) {
      if (j > 0) dependent.push(j - 1);
      continue;
    }
    for (let i = j + 1; i < k; i++) {
      const f = D[i][j] / D[j][j];
      if (f === 0) continue;
      for (let c = j + 1; c < k; c++) D[i][c] -= f * D[j][c];
    }
  }
  return dependent;
}
