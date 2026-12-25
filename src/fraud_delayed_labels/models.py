"""The three steps of the ladder: one rule, tuned classics, new methods. All have fit and score.

`fit(x, y, recent)` gets the labelled past and, for the methods that use it, the newest months whose
labels have not arrived yet.
"""

import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from .data import CATEGORIES

TUNED = Path(__file__).with_name("tuned.json")  # written by evals/tune.py from months 0 to 2
THREADS = int(os.getenv("THREADS", "2"))
CALENDAR = ["velocity_6h", "velocity_24h", "velocity_4w"]  # how busy the bank was, nearly a date


def tuned(name: str) -> dict:
    return json.loads(TUNED.read_text())[name]["settings"]


class Rule:
    """What an analyst writes in one line: one kind of housing first, then the bank's own risk
    score. Found on months 0 to 2; it never learns."""

    def fit(self, x, y, recent=None, seed: int = 0) -> "Rule":
        return self

    def score(self, x: pd.DataFrame) -> np.ndarray:
        risk = (x["credit_risk_score"].to_numpy() + 200) / 1000
        return (0.5 * (x["housing_status"] == "BA").to_numpy() + risk / 2).astype(float)


class Logistic:
    def __init__(self, alpha: float = 1.0, calendar: bool = True) -> None:
        self.alpha, self.calendar = alpha, calendar

    def _columns(self, x: pd.DataFrame) -> pd.DataFrame:
        return x if self.calendar else x.drop(columns=CALENDAR)

    def fit(self, x, y, recent=None, seed: int = 0) -> "Logistic":
        x = self._columns(x)
        numbers = [c for c in x if c not in CATEGORIES]
        self.model = make_pipeline(
            make_column_transformer(
                (
                    make_pipeline(
                        SimpleImputer(strategy="median", add_indicator=True),
                        QuantileTransformer(output_distribution="normal", random_state=seed),
                    ),
                    numbers,
                ),
                (OneHotEncoder(handle_unknown="ignore"), [c for c in CATEGORIES if c in x]),
            ),
            LogisticRegression(alpha=self.alpha, max_iter=500),
        )
        self.model.fit(x, y)
        return self

    def score(self, x) -> np.ndarray:
        return self.model.predict_proba(self._columns(x))[:, 1]


class Boosting:
    """LightGBM. `recent`: weigh the past so that it looks like the newest, unlabelled months."""

    def __init__(self, settings: dict, calendar: bool = True, weigh: bool = False, threads=THREADS):
        self.settings, self.calendar, self.weigh = settings, calendar, weigh
        self.threads = threads

    def _columns(self, x: pd.DataFrame) -> pd.DataFrame:
        return x if self.calendar else x.drop(columns=CALENDAR)

    def fit(self, x, y, recent=None, seed: int = 0) -> "Boosting":
        weight = likeness(x, recent, seed, self.threads) if self.weigh else None
        self.model = lgb.LGBMClassifier(
            **self.settings, random_state=seed, n_jobs=self.threads, verbose=-1
        ).fit(self._columns(x), y, sample_weight=weight)
        return self

    def score(self, x) -> np.ndarray:
        return self.model.predict_proba(self._columns(x))[:, 1]


def likeness(
    x: pd.DataFrame, recent: pd.DataFrame, seed: int = 0, threads: int = THREADS
) -> np.ndarray:
    """Weights for covariate shift: how much more often an application like this one occurs among
    the recent ones. From a classifier that tells old from recent; the calendar columns would make
    that trivial, so it does not see them. Cut at a tenth and at ten times."""
    old, new = x.drop(columns=CALENDAR), recent.drop(columns=CALENDAR)
    both = pd.concat([old, new], ignore_index=True)
    is_new = np.r_[np.zeros(len(old)), np.ones(len(new))]
    fold = np.random.default_rng(seed).integers(2, size=len(both))
    p = np.empty(len(both))
    for k in (0, 1):  # each half is judged by a classifier that has not seen it
        model = lgb.LGBMClassifier(
            n_estimators=60, num_leaves=15, min_child_samples=500, random_state=seed,
            n_jobs=threads, verbose=-1,
        ).fit(both[fold != k], is_new[fold != k])  # fmt: skip
        p[fold == k] = model.predict_proba(both[fold == k])[:, 1]
    p = p[: len(old)]
    weight = np.clip(p / (1 - p) * len(old) / len(new), 0.1, 10)
    return weight / weight.mean()


def new_share(p_recent: np.ndarray, share_then: float, rounds: int = 200) -> float:
    """The share of fraud among applications without labels, from the probabilities of a model that
    was trained when the share was `share_then` (Saerens, Latinne and Decaestecker, 2002). It
    assumes that fraud looks the same as before and only its amount has changed."""
    share = share_then
    for _ in range(rounds):
        p = correct(p_recent, share_then, share)
        if abs(p.mean() - share) < 1e-7:
            break
        share = float(p.mean())
    return share


def correct(p: np.ndarray, share_then: float, share_now: float) -> np.ndarray:
    """Probabilities for a new share of fraud. The order of the applications stays the same."""
    yes = p * share_now / share_then
    no = (1 - p) * (1 - share_now) / (1 - share_then)
    return yes / (yes + no)


def sample(y, size: int, seed: int = 0) -> np.ndarray:
    """Rows for a model that cannot read all of the past: the newest frauds and as many honest
    applications as fit, at most a third fraud. The rows are in order of month."""
    y, r = np.asarray(y, dtype=bool), np.random.default_rng(seed)
    fraud = np.flatnonzero(y)[-(size // 3) :]
    honest = np.flatnonzero(~y)
    honest = r.choice(honest, size=min(size - len(fraud), len(honest)), replace=False)
    return np.sort(np.r_[fraud, honest])


class Foundation:
    """TabICLv2 reads a sample of the labelled past as an example and answers; nothing is trained.
    Its probabilities are moved back from the share of fraud in the sample to that of the past."""

    def __init__(self, size: int, members: int = 4, threads: int = THREADS) -> None:
        self.size, self.members, self.threads = size, members, threads

    def fit(self, x, y, recent=None, seed: int = 0) -> "Foundation":
        from tabicl import TabICLClassifier

        rows = sample(y, self.size, seed)
        self.then, self.now = float(np.mean(y[rows])), float(np.mean(y))
        self.model = TabICLClassifier(
            n_estimators=self.members,
            kv_cache=True,
            device="cpu",
            n_jobs=self.threads,
            random_state=seed,
        ).fit(x.iloc[rows], y[rows])
        return self

    def score(self, x, chunk: int = 5000) -> np.ndarray:
        parts = [
            self.model.predict_proba(x.iloc[i : i + chunk])[:, 1] for i in range(0, len(x), chunk)
        ]
        return correct(np.concatenate(parts).astype(float), self.then, self.now)
