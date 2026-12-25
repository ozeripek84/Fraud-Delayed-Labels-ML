"""Numbers that a fraud team can use. None of them needs a cut at 0.5."""

import numpy as np
from sklearn.metrics import roc_auc_score

FPR = 0.05  # the measure of the authors of the data: at most 5% of honest applicants stopped
PER_DAY, DAYS = 200, 30  # reviews that the team can do
BUDGET = PER_DAY * DAYS  # in a month


def recall_at_fpr(y, score, fpr: float = FPR) -> float:
    """The share of the fraud above the score that `fpr` of the honest applications exceed. The
    cut is found on the same rows, so this measures the order of the scores, not a live system."""
    y, score = np.asarray(y, dtype=bool), np.asarray(score)
    cut = np.quantile(score[~y], 1 - fpr, method="higher")
    return float((score[y] > cut).mean())


def picked(score, budget: int = BUDGET) -> np.ndarray:
    """The rows with the highest scores, as many as the team can review."""
    chosen = np.zeros(len(score), dtype=bool)
    chosen[np.argsort(-np.asarray(score), kind="stable")[:budget]] = True
    return chosen


def auc(y, score) -> float:
    return float(roc_auc_score(y, score))


def log_loss(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def curve(y, p, bins: int = 10) -> list[dict]:
    """Calibration: rows sorted into groups of equal size by probability."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return [{"said": float(p[g].mean()), "seen": float(y[g].mean()), "n": len(g)} for g in groups]


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error: the mean gap between the probability and the share of fraud."""
    return float(sum(b["n"] * abs(b["said"] - b["seen"]) for b in curve(y, p, bins)) / len(y))


def psi(reference, now, bins: int = 10) -> float:
    """Population stability index: how far a distribution has moved. Missing values are a group of
    their own. Under 0.1 is usually read as calm, over 0.25 as a large shift."""
    if getattr(reference, "dtype", None) is not None and reference.dtype.name == "category":
        a, b = (x.value_counts(sort=False).to_numpy(dtype=float) for x in (reference, now))
    else:
        reference, now = (np.asarray(x, dtype=float) for x in (reference, now))
        seen = reference[~np.isnan(reference)]
        cuts = np.unique(np.quantile(seen, np.linspace(0, 1, bins + 1)[1:-1])) if len(seen) else []
        a, b = (
            np.append(
                np.bincount(np.searchsorted(cuts, x[~np.isnan(x)], side="left"),
                            minlength=len(cuts) + 1),
                np.isnan(x).sum(),
            ).astype(float)
            for x in (reference, now)
        )  # fmt: skip
    a, b = (np.maximum(x / x.sum(), 1e-4) for x in (a, b))
    return float(((b - a) * np.log(b / a)).sum())
