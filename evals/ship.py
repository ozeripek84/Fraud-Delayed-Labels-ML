"""Trains the two models that are shipped, as at the start of month 7 with labels one month late,
and measures both once on month 7. Writes web/model.json and evals/results/shipped.json.

uv run python evals/ship.py
"""

import json
import resource
import sys
import time

from fraud_delayed_labels import data, metrics, product, webmodel
from fraud_delayed_labels.data import MONTH, TARGET

MONTH_OF_TEST, DELAY = 7, 1


def judge(y, p) -> dict:
    return {
        "recall in budget": round(float(y[metrics.picked(p)].sum() / y.sum()), 4),
        "recall at 5%": round(metrics.recall_at_fpr(y, p), 4),
        "auc": round(metrics.auc(y, p), 4),
        "ece": round(metrics.ece(y, p), 5),
    }


def main() -> None:
    table = data.load()
    test = table[table[MONTH] == MONTH_OF_TEST]
    x, y = data.features(test), test[TARGET].to_numpy()
    start = time.perf_counter()
    ours = product.train(table, MONTH_OF_TEST, DELAY)
    seconds = time.perf_counter() - start
    product.save(ours)
    small = webmodel.train(table, MONTH_OF_TEST, DELAY)
    webmodel.save(small)
    start = time.perf_counter()
    score = ours.score(x)
    each = (time.perf_counter() - start) / len(x) * 1000
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1e9 if sys.platform == "darwin" else 1e6
    )
    found = {
        "month": MONTH_OF_TEST,
        "full": judge(y, score)
        | {
            "train, seconds": round(seconds, 1),
            "seconds for 1,000": round(each, 4),
            "size, MB": round((product.FOLDER / "model.txt").stat().st_size / 1e6, 2),
            "peak memory with the data, GB": round(peak, 1),
        },
        "browser": judge(y, webmodel.score(small, x))
        | {"size, MB": round(webmodel.FILE.stat().st_size / 1e6, 2)},
        "monitor": product.monitor(ours, table, MONTH_OF_TEST),
    }  # fmt: skip
    (data.ROOT / "evals" / "results" / "shipped.json").write_text(
        json.dumps(found, indent=1) + "\n"
    )
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
