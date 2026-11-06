/** Classification quality for binary models. */
import { ranks } from './descriptive.js';

/** Area under the ROC curve (rank-sum formulation). */
export function auc(y, score) {
  const r = ranks(Array.from(score));
  let events = 0, rankSum = 0;
  for (let i = 0; i < y.length; i++) if (y[i]) { events++; rankSum += r[i]; }
  const nonEvents = y.length - events;
  return events && nonEvents ? (rankSum - (events * (events + 1)) / 2) / (events * nonEvents) : NaN;
}

/** ROC curve points [fpr, tpr], thinned to about 150 points. */
export function rocCurve(y, score) {
  const order = Array.from(y, (_, i) => i).sort((a, b) => score[b] - score[a]);
  const events = y.reduce((a, b) => a + b, 0), nonEvents = y.length - events;
  const points = [[0, 0]];
  let tp = 0, fp = 0;
  order.forEach((idx, t) => {
    if (y[idx]) tp++; else fp++;
    const last = t === order.length - 1 || score[order[t + 1]] !== score[idx];
    if (last) points.push([fp / nonEvents, tp / events]);
  });
  const stride = Math.max(1, Math.floor(points.length / 150));
  return points.filter((_, i) => i % stride === 0 || i === points.length - 1);
}
