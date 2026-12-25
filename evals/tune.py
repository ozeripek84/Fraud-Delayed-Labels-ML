"""Settings, chosen on months 0 to 2 only: train on 0 and judge on 1, train on 0 and 1 and judge
on 2. The months of the test, 3 to 7, are not even loaded.

uv run python evals/tune.py
"""

import json
import time

import numpy as np

from fraud_delayed_labels import data, metrics, models

TRIES = 40
FOLDS = (([0], 1), ([0, 1], 2))


def draw(r: np.random.Generator) -> dict:
    return {
        "n_estimators": int(r.choice([100, 200, 400, 800])),
        "learning_rate": float(r.choice([0.01, 0.02, 0.05, 0.1])),
        "num_leaves": int(r.choice([7, 15, 31, 63])),
        "min_child_samples": int(r.choice([20, 100, 300, 1000])),
        "subsample": float(r.choice([0.6, 0.8, 1.0])),
        "subsample_freq": 1,
        "colsample_bytree": float(r.choice([0.3, 0.6, 1.0])),
        "reg_lambda": float(r.choice([0.0, 1.0, 10.0])),
        "scale_pos_weight": 1.0,
    }


def judge(make, table, x) -> dict:
    recall, auc = [], []
    for train, test in FOLDS:
        a, b = table[data.MONTH].isin(train), table[data.MONTH] == test
        score = make().fit(x[a], table[data.TARGET][a]).score(x[b])
        recall.append(metrics.recall_at_fpr(table[data.TARGET][b], score))
        auc.append(metrics.auc(table[data.TARGET][b], score))
    return {"recall": round(float(np.mean(recall)), 4), "auc": round(float(np.mean(auc)), 4)}


def main() -> None:
    table = data.load([0, 1, 2])
    x, tries = data.features(table), {"logistic": [], "boosting": []}
    for alpha in (1000.0, 100.0, 10.0, 1.0):
        for calendar in (True, False):
            s = {"alpha": alpha, "calendar": calendar}
            tries["logistic"].append(
                {"settings": s} | judge(lambda s=s: models.Logistic(**s), table, x)
            )
    r = np.random.default_rng(1)
    for number in range(TRIES):
        s = {"settings": draw(r), "calendar": bool(number % 2)}
        start = time.perf_counter()
        found = judge(lambda s=s: models.Boosting(**s), table, x)
        tries["boosting"].append({"settings": s} | found)
        print(number, found, s, round(time.perf_counter() - start), "s", flush=True)
    rule = judge(models.Rule, table, x)
    best = {name: max(t, key=lambda t: t["recall"]) for name, t in tries.items()}
    print("rule", rule, *best.items(), sep="\n")
    lines = [f' "{name}": {json.dumps(b)}' for name, b in ({"rule": rule} | best).items()]
    models.TUNED.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    out = data.ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    rows = [json.dumps({"model": n} | t) for n, ts in tries.items() for t in ts]
    (out / "tuning.json").write_text("[\n" + ",\n".join(rows) + "\n]\n")


if __name__ == "__main__":
    main()
