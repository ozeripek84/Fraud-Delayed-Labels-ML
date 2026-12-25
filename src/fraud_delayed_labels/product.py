"""The model that is shipped: LightGBM, the cut that fits the budget, and what the monitor needs.

A folder with two files, `model.txt` and `about.json`. No row of the data is in them.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import data, leaks, metrics, models, replay
from .data import CATEGORIES, MONTH, ROOT, TARGET

FOLDER = ROOT / "models"


@dataclass
class Product:
    booster: lgb.Booster
    about: dict

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster.predict(x[self.about["inputs"]]))

    def reasons(self, x: pd.DataFrame, top: int = 3) -> list[list[str]]:
        """The inputs that raised each score most."""
        parts = np.asarray(self.booster.predict(x[self.about["inputs"]], pred_contrib=True))[:, :-1]
        order = np.argsort(-parts, axis=1)[:, :top]
        return [
            [self.about["inputs"][c] for c in row if parts[i, c] > 0] for i, row in enumerate(order)
        ]

    def outside(self, one: dict) -> list[str]:
        """Inputs beyond anything in the training data."""
        return [
            c
            for c, (low, high) in self.about["limits"].items()
            if one.get(c) is not None and not low <= one[c] <= high
        ]


def train(
    table: pd.DataFrame, month: int, delay: int, seed: int = 0, budget: int = metrics.BUDGET
) -> Product:
    """As a bank could do it at the start of `month`, when labels arrive `delay` months late."""
    k = replay.known(table, month, delay)
    leaks.check(k.x, k.y)
    booster = models.Boosting(**models.tuned("boosting")).fit(k.x, k.y, seed=seed).model.booster_
    inputs = booster.feature_name()
    x = data.features(table[table[MONTH] == month - 1])[inputs]  # the newest, labels not needed
    score = np.asarray(booster.predict(x))
    watch = {c: metrics.groups(x[c]) for c in x}
    numbers = [c for c in inputs if c not in CATEGORIES]
    about = {
        "inputs": inputs,
        "month": month,
        "delay": delay,
        "trained on": len(k.y),
        "last month with labels": month - 1 - delay,
        "share of fraud": float(np.mean(k.y)),
        "cut": float(np.sort(score)[::-1][min(budget, len(score)) - 1]),
        "budget": budget,
        "limits": {  # rounded: 0.9 is stored as 0.89999998
            c: [round(float(v), 6) for v in (k.x[c].min(), k.x[c].max())] for c in numbers
        },
        "watch": {
            c: {"cuts": cuts, "counts": metrics.counts(x[c], cuts).tolist()}
            for c, cuts in watch.items()
        },
        "scores": {
            "cuts": (cuts := metrics.groups(score)),
            "counts": metrics.counts(score, cuts).tolist(),
        },
    }
    return Product(booster, about)


def save(product: Product, folder: Path = FOLDER) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    product.booster.save_model(folder / "model.txt")
    (folder / "about.json").write_text(json.dumps(product.about, indent=1) + "\n")


def load(folder: Path = FOLDER) -> Product:
    if not (folder / "about.json").exists():
        raise SystemExit(f"There is no model in {folder}. Train one first: uv run fraud train")
    return Product(
        lgb.Booster(model_file=folder / "model.txt"),
        json.loads((folder / "about.json").read_text()),
    )


def watch(product: Product, x: pd.DataFrame, score: np.ndarray) -> dict:
    """What can be said about new applications before any label arrives."""
    about = product.about
    inputs = {
        c: round(metrics.moved(w["counts"], metrics.counts(x[c], w["cuts"])), 4)
        for c, w in about["watch"].items()
    }
    s = about["scores"]
    drift = metrics.moved(s["counts"], metrics.counts(score, s["cuts"]))
    return {
        "applications": len(x),
        "stopped": int((score >= about["cut"]).sum()),
        "stopped, share": round(float((score >= about["cut"]).mean()), 4),
        "score psi": round(drift, 4),
        "score alarm": drift > replay.SCORE_DRIFT,
        "inputs that moved": {
            c: v for c, v in sorted(inputs.items(), key=lambda i: -i[1]) if v > replay.INPUT_DRIFT
        },
    }


def monitor(product: Product, table: pd.DataFrame, month: int) -> dict:
    """The report at the end of a month: drift and alarms of this month, and the result of the
    month whose labels have just arrived."""
    now = table[table[MONTH] == month]
    if now.empty:
        raise SystemExit(f"There are no applications of month {month}.")
    out = {"month": month} | watch(product, data.features(now), product.score(data.features(now)))
    known = month - product.about["delay"]
    then = table[table[MONTH] == known]
    out["labels arrived for month"] = known
    if known <= product.about["last month with labels"] or then.empty:
        return out | {"recall in budget": None}  # the model was trained on them
    y = then[TARGET].to_numpy()
    picked = metrics.picked(product.score(data.features(then)), product.about["budget"])
    return out | {"recall in budget": round(float(y[picked].sum() / y.sum()), 4)}
