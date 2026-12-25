"""A small relative of the model that runs in a browser: twelve inputs that a person can type.

web/model.json holds the cuts and leaves of its trees, the limits of the inputs and the scores at
every half percent of a month. No row of the data is in it. web/model.js computes what `predict`
computes here.
"""

import json
import math
from bisect import bisect_right

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import models, replay
from .data import CATEGORIES, MONTH, ROOT, features

FILE = ROOT / "web" / "model.json"
NUMBERS = [
    "income",
    "name_email_similarity",
    "customer_age",
    "credit_risk_score",
    "proposed_credit_limit",
    "current_address_months_count",
    "has_other_cards",
    "phone_home_valid",
    "email_is_free",
    "keep_alive_session",
]
WORDS = ["housing_status", "device_os"]
STEPS = 200
SETTINGS = {  # small by choice, not tuned
    "n_estimators": 100, "num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 500,
    "verbose": -1, "random_state": 0, "n_jobs": models.THREADS,
}  # fmt: skip


def table(x: pd.DataFrame) -> pd.DataFrame:
    """Every word becomes a column of its own, so that a tree only asks "at most this number?"."""
    out = x[NUMBERS].astype(float).round(6)
    for c in WORDS:
        for word in CATEGORIES[c]:
            out[f"{c}={word}"] = (x[c] == word).astype(float)
    return out


def _flat(node: dict, out: list) -> int:
    """A tree as a list of [column, cut, left, right, where a missing value goes] or [value]."""
    at = len(out)
    out.append(None)
    if "leaf_value" in node:
        out[at] = [round(node["leaf_value"], 5)]
    else:
        left, right = _flat(node["left_child"], out), _flat(node["right_child"], out)
        missing = left if node["default_left"] else right
        out[at] = [node["split_feature"], node["threshold"], left, right, missing]
    return at


def train(whole: pd.DataFrame, month: int, delay: int) -> dict:
    k = replay.known(whole, month, delay)
    x = table(k.x)
    booster = lgb.LGBMClassifier(**SETTINGS).fit(x.to_numpy(), k.y).booster_
    trees = []
    for t in booster.dump_model()["tree_info"]:
        nodes: list = []
        _flat(t["tree_structure"], nodes)
        trees.append(nodes)
    model = {
        "columns": list(x),
        "limits": {
            c: [round(float(v), 4) for v in (x[c].min(), x[c].median(), x[c].max())]
            for c in NUMBERS
        },
        "choices": {c: CATEGORIES[c] for c in WORDS},
        "last_month_with_labels": month - 1 - delay,
        "share_of_fraud": round(float(np.mean(k.y)), 5),
        "trees": trees,
    }
    newest = whole[whole[MONTH] == month - 1]
    p = score(model, features(newest))
    model["applications_a_month"] = len(newest)
    model["ranks"] = np.quantile(p, np.arange(1, STEPS) / STEPS).round(7).tolist()
    return model


def _walk(nodes: list, row: list) -> float:
    n = nodes[0]
    while len(n) > 1:
        v = row[n[0]]
        n = nodes[n[4] if v is None else n[2] if v <= n[1] else n[3]]
    return n[0]


def predict(model: dict, one: dict, per_day: int = 200) -> dict:
    """one: an application as a dictionary; None for an unknown number."""
    row = []
    for c in model["columns"]:
        name, _, word = c.partition("=")
        row.append(float(one[name] == word) if word else one[name])
    total = 0.0
    for nodes in model["trees"]:
        total += _walk(nodes, row)
    p = 1 / (1 + math.exp(-total))
    above = 1 - bisect_right(model["ranks"], p) / STEPS  # the share of a month that is as risky
    room = per_day * 30 / model["applications_a_month"]
    return {"probability": p, "top_share": above, "review": above <= room}


def score(model: dict, x: pd.DataFrame) -> np.ndarray:
    """The probabilities of many applications at once."""
    columns, total = table(x).to_numpy(), np.zeros(len(x))
    for nodes in model["trees"]:
        at = np.zeros(len(x), dtype=int)
        size = np.array([len(n) > 1 for n in nodes])
        f, cut, left, right, missing = (
            np.array([n[i] if len(n) > 1 else 0 for n in nodes]) for i in range(5)
        )
        leaf = np.array([n[0] if len(n) == 1 else 0.0 for n in nodes])
        while (todo := size[at]).any():
            v = columns[np.arange(len(x)), f[at]]
            step = np.where(np.isnan(v), missing[at], np.where(v <= cut[at], left[at], right[at]))
            at = np.where(todo, step, at)
        total += leaf[at]
    return 1 / (1 + np.exp(-total))


def save(model: dict) -> None:
    FILE.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")


def load() -> dict:
    return json.loads(FILE.read_text())
