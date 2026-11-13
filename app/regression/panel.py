"""The panel / time structure of the rows used by a model: one place that sorts, checks and describes it.

`structure(entities, time)` takes the entity key and time number of every row used (either may be None) and returns the
row order to sort by, plus facts about the layout. Every panel estimator and every time-series test goes through it, so
none of them depends on the order the rows happen to be stored in."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Structure:
    order: np.ndarray                      # indices that sort the rows by (entity, time)
    time_rank: np.ndarray                  # integer period code per row, in sorted order (0 = earliest)
    duplicates: int                        # rows sharing the same (entity, time)
    entities: int
    periods: int
    balanced: bool
    gaps: bool                             # an entity skips a period that other entities have
    time_given: bool

    @property
    def ok(self) -> bool:
        return self.duplicates == 0


def structure(entities: np.ndarray | None, time: np.ndarray | None) -> Structure:
    n = len(entities) if entities is not None else len(time) if time is not None else 0
    if n == 0:
        return Structure(np.arange(0), np.arange(0), 0, 0, 0, True, False, False)
    ent_codes = np.unique(entities, return_inverse=True)[1] if entities is not None else np.zeros(n, dtype=int)
    if time is None:                                    # no time variable: order of appearance within each entity
        order = np.argsort(ent_codes, kind="stable")
        rank = pd.Series(ent_codes[order]).groupby(ent_codes[order]).cumcount().to_numpy()
        time_given = False
        dup = 0
    else:
        order = np.lexsort((time, ent_codes))
        t_sorted = time[order]
        rank = np.unique(t_sorted, return_inverse=True)[1]
        time_given = True
        frame = pd.DataFrame({"e": ent_codes[order], "t": t_sorted})
        dup = int(frame.duplicated().sum())
    e_sorted = ent_codes[order]
    periods = int(rank.max()) + 1 if len(rank) else 0
    counts = np.bincount(e_sorted)
    counts = counts[counts > 0]
    balanced = bool(len(set(counts.tolist())) == 1)
    gaps = False
    if time_given and len(counts) > 1:
        per_entity = pd.DataFrame({"e": e_sorted, "r": rank}).groupby("e")["r"].agg(["min", "max", "count"])
        gaps = bool(((per_entity["max"] - per_entity["min"] + 1) != per_entity["count"]).any())
    return Structure(order, rank, dup, int(len(counts)), periods, balanced, gaps, time_given)
