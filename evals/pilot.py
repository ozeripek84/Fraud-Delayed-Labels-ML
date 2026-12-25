"""How much of the past can TabICLv2 read on a free machine, and does it help? Months 0 to 2 only.

uv run --extra foundation python evals/pilot.py
"""

import json
import resource
import time

import numpy as np

from fraud_delayed_labels import data, metrics, models

SIZES = (3_000, 10_000, 30_000)  # with 60,000 the machine with 16 GB broke off
HONEST = 10_000  # honest applications of month 2 that are scored, with every fraud


def main() -> None:
    table = data.load([0, 1, 2])
    x, y = data.features(table), table[data.TARGET].to_numpy()
    past, test = np.flatnonzero(table[data.MONTH] < 2), np.flatnonzero(table[data.MONTH] == 2)
    honest = np.random.default_rng(0).choice(test[y[test] == 0], HONEST, replace=False)
    test = np.sort(np.r_[test[y[test] == 1], honest])
    settings, rows = models.tuned("boosting"), []

    def judge(name, size, model, train) -> None:
        start = time.perf_counter()
        model.fit(x.iloc[train], y[train])
        middle = time.perf_counter()
        score = model.score(x.iloc[test])
        row = {
            "model": name,
            "rows read": size,
            "recall at 5%": round(metrics.recall_at_fpr(y[test], score), 4),
            "auc": round(metrics.auc(y[test], score), 4),
            "fit, seconds": round(middle - start, 1),
            "score 1,000, seconds": round((time.perf_counter() - middle) / len(test) * 1000, 2),
            "peak memory, GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
        }
        rows.append(row)
        print(row, flush=True)
        (data.ROOT / "evals" / "results").mkdir(exist_ok=True)
        lines = ",\n".join(json.dumps(r) for r in rows)
        (data.ROOT / "evals" / "results" / "pilot.json").write_text(f"[\n{lines}\n]\n")

    judge("LightGBM", len(past), models.Boosting(**settings), past)
    for size in SIZES:
        judge("LightGBM", size, models.Boosting(**settings), past[models.sample(y[past], size)])
        judge("TabICLv2", size, models.Foundation(size), past)


if __name__ == "__main__":
    main()
