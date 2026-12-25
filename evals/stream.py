"""Plays months 3 to 7 for every model, delay, rule and control. Leaves one score for every
application in cache/ (never in git: it follows the rows of the data) and what each run cost.

uv run python evals/stream.py --share 1/8
uv run --extra foundation python evals/stream.py --foundation --share 1/8
"""

import argparse
import json
import time
from functools import partial

import numpy as np
import pandas as pd

from fraud_delayed_labels import data, metrics, models, replay
from fraud_delayed_labels.data import MONTH, TARGET

CACHE = data.ROOT / "cache"
MONTHS = range(replay.FIRST, replay.LAST + 1)
DELAYS = (0, 1, 2)
SEEDS = range(5)
# Rows that TabICLv2 reads. Chosen with evals/pilot.py on months 0 to 2: 30,000 found no more
# fraud and needed six times the time and nearly all the memory.
READS = 10_000
HONEST = 10_000  # honest applications a month that TabICLv2 scores, with every fraud


def make(name: str):
    return {
        "rule": models.Rule,
        "logistic": lambda: models.Logistic(**models.tuned("logistic")),
        "boosting": lambda: models.Boosting(**models.tuned("boosting")),
        "weighted": lambda: models.Boosting(**models.tuned("boosting"), weigh=True),
        "foundation": lambda: models.Foundation(READS),
        "boosting, same sample": lambda: models.Boosting(**models.tuned("boosting")),
    }[name]()


def shuffled_months(table: pd.DataFrame) -> pd.DataFrame:
    """The same months, as large as before, but filled at random."""
    order = np.random.default_rng(99).permutation(len(table))
    return table.iloc[order].reset_index(drop=True).assign(**{MONTH: table[MONTH].to_numpy()})


def monthly(table, name: str, delay: int, seed: int, change=None, rows=None) -> tuple[dict, list]:
    """Trained again every month. change(known, month) may damage or cut the past; rows(month)
    names the applications to score, all if None."""
    scores, notes = {}, []
    for month in MONTHS:
        k = replay.known(table, month, delay)
        if change:
            k = change(k, month)
        now = data.features(table[table[MONTH] == month])
        if rows:
            now = now.loc[rows(month)]
        start = time.perf_counter()
        model = make(name).fit(k.x, k.y, k.recent, seed=seed)
        middle = time.perf_counter()
        scores[month] = pd.Series(model.score(now), index=now.index)
        end = time.perf_counter()
        note = {"month": month, "trained on": len(k.y), "fit": round(middle - start, 2)}
        note |= {"score": round(end - middle, 2), "scored": len(now)}
        if name == "boosting":  # how much fraud is there now? asked without labels
            note["share then"] = float(np.mean(k.y))
            note["share now, estimated"] = models.new_share(
                model.score(k.recent), note["share then"]
            )
        notes.append(note)
    return scores, notes


def cut(table, delay: int, seed: int):
    """As many rows as the delay leaves, but drawn from all of the past."""

    def change(k: replay.Known, month: int) -> replay.Known:
        size = int((table[MONTH] <= month - 1 - delay).sum())
        rows = np.sort(np.random.default_rng(seed).choice(len(k.y), size, replace=False))
        return replay.Known(k.x.iloc[rows], k.y[rows], k.recent)

    return change


def same_sample(seed: int):
    """What TabICLv2 reads. LightGBM is not told how much fraud there really is: only the order of
    its scores is compared."""

    def change(k: replay.Known, month: int) -> replay.Known:
        rows = models.sample(k.y, READS, seed)
        return replay.Known(k.x.iloc[rows], k.y[rows], k.recent)

    return change


def mixed_labels(k: replay.Known, month: int) -> replay.Known:
    return replay.Known(k.x, np.random.default_rng(month).permutation(k.y), k.recent)


def random_split(table, seed: int) -> tuple[dict, list]:
    """The usual mistake: training rows drawn from all months, the future too. As many rows as a
    delay of one month leaves. The rows that are scored are never among them."""
    scores, notes, r = {}, [], np.random.default_rng(seed)
    x, y = data.features(table), table[TARGET].to_numpy()
    for month in MONTHS:
        size = int((table[MONTH] <= month - 2).sum())
        here = np.flatnonzero(table[MONTH] == month)
        half = r.random(len(here)) < 0.5
        parts = []
        for test in (here[half], here[~half]):
            pool = np.setdiff1d(np.arange(len(table)), test)
            train = r.choice(pool, size, replace=False)
            model = make("boosting").fit(x.iloc[train], y[train], seed=seed)
            parts.append(pd.Series(model.score(x.iloc[test]), index=test))
        scores[month] = pd.concat(parts).sort_index()
        notes.append({"month": month, "trained on": size})
    return scores, notes


def reference(seed: int) -> float:
    """Recall within the budget that the bank expects: from months 1 and 2, before the test."""
    table, found = data.load([0, 1, 2]), []
    for last, test in ((0, 1), (1, 2)):
        a, b = table[MONTH] <= last, table[MONTH] == test
        x, y = data.features(table), table[TARGET].to_numpy()
        score = make("boosting").fit(x[a], y[a], seed=seed).score(x[b])
        found.append(y[b][metrics.picked(score)].sum() / y[b].sum())
    return float(np.mean(found))


def policy(table, number: int, delay: int, seed: int) -> tuple[dict, list]:
    seconds = []

    def fit(k: replay.Known, month: int):
        start = time.perf_counter()
        model = make("boosting").fit(k.x, k.y, seed=seed)
        seconds.append(round(time.perf_counter() - start, 2))
        return model.score

    expected = reference(seed)
    played = replay.play(table, replay.POLICIES[number], delay, fit, expected)
    scores = {
        m: pd.Series(s, index=table.index[table[MONTH] == m]) for m, s in played.scores.items()
    }
    states = [vars(s) for s in played.states]
    return scores, [{"trained": played.trained, "fit": seconds, "expected": expected,
                     "states": states}]  # fmt: skip


def jobs(foundation: bool) -> dict:
    """name: what to run on the table"""
    if foundation:

        def rows(month: int, table) -> pd.Index:
            now = table[table[MONTH] == month]
            honest = now.index[now[TARGET] == 0]
            r = np.random.default_rng(month)
            return now.index[now[TARGET] == 1].union(r.choice(honest, HONEST, replace=False))

        out = {}
        for delay in DELAYS:
            for name in ("foundation", "boosting, same sample"):
                # the model takes its own sample; LightGBM gets the same one
                change = same_sample(0) if name != "foundation" else None
                out[f"{name}|{delay}|0"] = lambda t, n=name, d=delay, c=change: monthly(
                    t, n, d, 0, c, partial(rows, table=t)
                )
        return out
    out = {}
    for delay in DELAYS:
        for name in ("rule", "logistic"):
            out[f"{name}|{delay}|0"] = lambda t, n=name, d=delay: monthly(t, n, d, 0)
        for seed in SEEDS:
            for name in ("boosting", "weighted"):
                if (name, delay) != ("weighted", 0):  # without a delay nothing is unlabelled
                    out[f"{name}|{delay}|{seed}"] = lambda t, n=name, d=delay, s=seed: monthly(
                        t, n, d, s
                    )
            out[f"months shuffled|{delay}|{seed}"] = lambda t, d=delay, s=seed: monthly(
                shuffled_months(t), "boosting", d, s
            )
            if delay:
                out[f"fewer labels|{delay}|{seed}"] = lambda t, d=delay, s=seed: monthly(
                    t, "boosting", 0, s, cut(t, d, s)
                )
                out[f"months shuffled, fewer labels|{delay}|{seed}"] = lambda t, d=delay, s=seed: (
                    monthly(shuffled_months(t), "boosting", 0, s, cut(t, d, s))
                )
                for number in (0, 2, 3):  # every month: that is boosting|delay|seed
                    out[f"{replay.POLICIES[number].name}|{delay}|{seed}"] = (
                        lambda t, n=number, d=delay, s=seed: policy(t, n, d, s)
                    )
    for seed in SEEDS:
        out[f"random split|1|{seed}"] = lambda t, s=seed: random_split(t, s)
        out[f"labels shuffled|1|{seed}"] = lambda t, s=seed: monthly(
            t, "boosting", 1, s, mixed_labels
        )
    out["months shuffled, never|1|0"] = lambda t: policy(shuffled_months(t), 0, 1, 0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", default="1/1")
    parser.add_argument("--foundation", action="store_true")
    parser.add_argument("--only", help="run only the jobs whose name begins like this")
    args = parser.parse_args()
    part, parts = map(int, args.share.split("/"))
    CACHE.mkdir(exist_ok=True)
    table = data.load()
    todo = [(n, f) for n, f in jobs(args.foundation).items() if n.startswith(args.only or "")]
    for number, (name, run) in enumerate(todo):
        file = CACHE / f"{name.replace('|', '_').replace(' ', '-')}.parquet"
        if number % parts != part - 1 or file.exists():
            continue
        start = time.perf_counter()
        scores, notes = run(table)
        one = pd.concat(scores.values()).astype("float32").rename("score")
        one.index.name = "row"
        one.to_frame().to_parquet(file)
        file.with_suffix(".json").write_text(json.dumps({"job": name, "notes": notes}))
        print(name, len(one), round(time.perf_counter() - start), "s", flush=True)


if __name__ == "__main__":
    main()
