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


def groups(reference, bins: int = 10) -> list[float] | None:
    """Where to cut a number into groups of about equal size; None for a category, which has its
    own groups."""
    if reference.dtype.name == "category":
        return None
    seen = np.asarray(reference, dtype=float)
    seen = seen[~np.isnan(seen)]
    if not len(seen):
        return []
    return np.unique(np.quantile(seen, np.linspace(0, 1, bins + 1)[1:-1])).tolist()


def counts(x, cuts: list[float] | None) -> np.ndarray:
    """How many values fall into each group. Missing values are a group of their own."""
    if cuts is None:
        return x.value_counts(sort=False).to_numpy(dtype=float)
    x = np.asarray(x, dtype=float)
    empty = np.isnan(x)
    inside = np.bincount(np.searchsorted(cuts, x[~empty], side="left"), minlength=len(cuts) + 1)
    return np.append(inside, empty.sum()).astype(float)


def moved(before: np.ndarray, now: np.ndarray) -> float:
    """PSI of two rows of counts."""
    a, b = (np.maximum(np.asarray(x) / np.sum(x), 1e-4) for x in (before, now))
    return float(((b - a) * np.log(b / a)).sum())


def psi(reference, now, bins: int = 10) -> float:
    """Population stability index: how far a distribution has moved. Under 0.1 is usually read as
    calm, over 0.25 as a large shift."""
    cuts = groups(reference, bins)
    return moved(counts(reference, cuts), counts(now, cuts))
