"""Stops a training whose inputs know the answer."""

import numpy as np
import pandas as pd

from . import metrics

LIMIT = 0.8  # the best single input of the real data reaches 0.66 on months 0 to 2


def alone(x: pd.DataFrame, y) -> dict[str, float]:
    """How well each input ranks the fraud without the others, whichever way it points."""
    y, out = np.asarray(y), {}
    for column in x:
        v = x[column]
        if v.dtype.name == "category":
            v = v.astype(object).map(pd.Series(y, index=v.index).groupby(v.astype(object)).mean())
        v = np.asarray(v, dtype=float)
        found = metrics.auc(y, np.where(np.isnan(v), np.nanmin(v) - 1, v))
        out[column] = max(found, 1 - found)
    return out


def check(x: pd.DataFrame, y) -> None:
    """An input that nearly tells the label alone was probably written down after the fraud was
    known. A weak leak passes: this check replaces no knowledge of where a column comes from."""
    found = {c: round(a, 3) for c, a in alone(x, y).items() if a > LIMIT}
    if found:
        raise ValueError(
            f"These inputs tell the label nearly alone (AUC over {LIMIT}): {found}. "
            "Were they known at the time of the application?"
        )
