"""From the scores in cache/ to every number in the README: evals/results/measured.json.

uv run python evals/measure.py

Needs the data and the scores of evals/stream.py, so it runs where they are; the file it writes
holds only sums over many applications.
"""

import json
import statistics
from typing import ClassVar

import numpy as np
import pandas as pd
import stream

from fraud_delayed_labels import data, metrics, models, replay
from fraud_delayed_labels.data import MONTH, TARGET

RESULTS = data.ROOT / "evals" / "results"
LIMIT, AGE = "proposed_credit_limit", "customer_age"
REVIEW = 10  # what one review costs; a caught fraud saves the credit limit
MONTHS = list(stream.MONTHS)
OLD = 50
DRAWS = 1000


class Scores:
    """The scores of one job, for each month, next to what happened."""

    rows: ClassVar[list[pd.DataFrame]] = []  # shared by the jobs that scored the same applications

    def __init__(self, table: pd.DataFrame, name: str, delay: int, seed: int) -> None:
        file = stream.CACHE / f"{name}_{delay}_{seed}.parquet".replace(" ", "-")
        self.notes = json.loads(file.with_suffix(".json").read_text())["notes"]
        score = pd.read_parquet(file)["score"].astype(float)
        want = table.loc[score.index]
        rows = next((r for r in self.rows if r.equals(want)), want)
        if rows is want:
            self.rows.append(want)
        self.months = {
            m: (rows[here], score[here].to_numpy())
            for m in MONTHS
            for here in [(rows[MONTH] == m).to_numpy()]
        }

    def flags(self, choose) -> dict[int, np.ndarray]:
        """choose(applications, scores) says which ones are stopped."""
        return {m: choose(rows, s) for m, (rows, s) in self.months.items()}


def seeds(table, name: str, delay: int) -> list[Scores]:
    pattern = f"{name}_{delay}_*.parquet".replace(" ", "-")
    found = sorted(int(f.stem.rsplit("_", 1)[1]) for f in stream.CACHE.glob(pattern))
    if not found:
        raise SystemExit(f"cache/ has no scores for {name}, delay {delay}")
    return [Scores(table, name, delay, seed) for seed in found]


def in_budget(rows, score, budget: int = metrics.BUDGET) -> np.ndarray:
    return metrics.picked(score, budget)


def by_loss(rows, score) -> np.ndarray:
    """The applications with the highest probability times credit limit."""
    return metrics.picked(score * rows[LIMIT].to_numpy(dtype=float))


def at_fpr(rows, score) -> np.ndarray:
    honest = (rows[TARGET] == 0).to_numpy()
    return score > np.quantile(score[honest], 1 - metrics.FPR, method="higher")


def caught(runs: list[Scores], choose) -> pd.DataFrame:
    """One row per fraud: its month, its credit limit, and in what share of the seeds it is
    stopped."""
    parts = []
    for month in MONTHS:
        rows = runs[0].months[month][0]
        fraud = (rows[TARGET] == 1).to_numpy()
        stopped = np.mean([choose(*r.months[month])[fraud] for r in runs], axis=0)
        parts.append(
            pd.DataFrame(
                {MONTH: month, "limit": rows[LIMIT][fraud].astype(float), "stopped": stopped},
                index=rows.index[fraud],
            )
        )
    return pd.concat(parts)


def spread(values: list[float], digits: int = 4) -> dict:
    values = [float(v) for v in values]
    return {
        "mean": round(statistics.mean(values), digits),
        "low": round(min(values), digits),
        "high": round(max(values), digits),
    }


def recall(run: Scores, choose) -> float:
    c = caught([run], choose)
    return float(c["stopped"].mean())


def money(run: Scores, choose, review: float = REVIEW, share: float = 1.0) -> float:
    c = caught([run], choose)
    alarms = sum(f.sum() for f in run.flags(choose).values())
    return float((c["stopped"] * c["limit"]).sum() * share - review * alarms)


def difference(a: pd.DataFrame, b: pd.DataFrame, value: str = "share") -> dict:
    """a minus b on the same frauds, with a 95% interval: frauds are drawn again within each
    month. The cuts are kept, as thousands of honest applications settle them."""
    if not a.index.equals(b.index):
        raise ValueError("not the same applications")
    gain = (a["stopped"] - b["stopped"]).to_numpy()
    if value == "money":
        gain = gain * a["limit"].to_numpy()
    r, total = np.random.default_rng(7), np.zeros(DRAWS)
    for month in MONTHS:
        mine = gain[(a[MONTH] == month).to_numpy()]
        total += mine[r.integers(len(mine), size=(DRAWS, len(mine)))].sum(axis=1)
    scale = 1 if value == "money" else len(gain)
    low, high = np.percentile(total / scale, [2.5, 97.5])
    digits = 0 if value == "money" else 4
    return {
        "difference": round(float(gain.sum() / scale), digits),
        "low": round(float(low), digits),
        "high": round(float(high), digits),
    }


def row(runs: list[Scores]) -> dict:
    """What the tables show about one model at one delay."""
    monthly = [statistics.mean(recall_of_month(r, m) for r in runs) for m in MONTHS]
    return {
        "recall in budget": spread([recall(r, in_budget) for r in runs]),
        "recall at 5%": spread([recall(r, at_fpr) for r in runs]),
        "auc": spread(
            [
                statistics.mean(metrics.auc(rows[TARGET], s) for rows, s in r.months.values())
                for r in runs
            ]
        ),
        "money": spread([money(r, in_budget) for r in runs], 0),
        "by month": [round(v, 4) for v in monthly],
    }


def recall_of_month(run: Scores, month: int) -> float:
    rows, score = run.months[month]
    y = rows[TARGET].to_numpy()
    return float(y[in_budget(rows, score)].sum() / y.sum())


def delays(runs: dict) -> dict:
    out = {"models": {}, "cost of the delay": {}, "against LightGBM": {}}
    stopped = {key: caught(r, in_budget) for key, r in runs.items()}
    for (name, delay), r in runs.items():
        out["models"].setdefault(name, {})[str(delay)] = row(r)
        if name in ("rule", "logistic", "weighted"):
            out["against LightGBM"].setdefault(name, {})[str(delay)] = difference(
                stopped[name, delay], stopped["boosting", delay]
            )
    for delay in (1, 2):
        out["cost of the delay"][str(delay)] = {
            "all": difference(stopped["boosting", delay], stopped["boosting", 0]),
            "fewer labels": difference(stopped["fewer labels", delay], stopped["boosting", 0]),
            "older labels": difference(stopped["boosting", delay], stopped["fewer labels", delay]),
        }
    return out


def policies(table, runs: dict) -> dict:
    out = {}
    for delay in (1, 2):
        monthly = runs["boosting", delay]
        rules = {"every month": monthly}
        for p in replay.POLICIES:
            if p.name != "every month":
                rules[p.name] = seeds(table, p.name, delay)
        never, table_ = caught(rules["never"], in_budget), {}
        for name in [p.name for p in replay.POLICIES]:
            r = rules[name]
            if name == "every month":
                trainings, seconds = [len(MONTHS)], [sum(n["fit"] for n in x.notes) for x in r]
            else:
                trainings = [len(x.notes[0]["trained"]) for x in r]
                seconds = [sum(x.notes[0]["fit"]) for x in r]
            mine = caught(r, in_budget)
            table_[name] = row(r) | {
                "trainings": spread(trainings, 1),
                "seconds": spread(seconds, 1),
                "recall against never": difference(mine, never),
                "money against never": difference(mine, never, "money"),
                "money against every month": difference(mine, caught(monthly, in_budget), "money"),
            }
        out[str(delay)] = table_
    return out


def alarms(table) -> list[dict]:
    """The model that is never trained again: what the monitor sees and when, against what really
    happens. Delay of one month."""
    runs = seeds(table, "never", 1)
    first = runs[0]
    rows, score = first.months[MONTHS[0]]
    cut = np.sort(score)[::-1][metrics.BUDGET - 1]  # stops 6,000 in the first month, then fixed
    late = seeds(table, "never", 2)[0].notes[0]["states"]
    out = []
    for i, month in enumerate(MONTHS):
        rows, score = first.months[month]
        honest = (rows[TARGET] == 0).to_numpy()
        state = first.notes[0]["states"][i - 1] if i else {}
        out.append(
            {
                "month": month,
                "applications": len(rows),
                "share of fraud": round(float(rows[TARGET].mean()), 5),
                "recall in budget": round(
                    statistics.mean(recall_of_month(r, month) for r in runs), 4
                ),
                "score psi, known at the start": state.get("score_psi"),
                "score psi, 2 months late": late[i - 1]["score_psi"] if i else None,
                "input psi, known at the start": state.get("input_psi"),
                "drop, known at the start": state.get("drop"),
                "alarms with a fixed cut": int((score >= cut).sum()),
                "false alarms with a fixed cut": round(float((score[honest] >= cut).mean()), 4),
            }
        )
    return out


def budget(runs: list[Scores]) -> dict:
    out = {"by size": [], "by cost": [], "order": {}}
    for per_day in (50, 100, 200, 400):
        size = per_day * metrics.DAYS

        def choose(rows, s, size=size):
            return in_budget(rows, s, size)

        found = [recall(r, choose) for r in runs]
        frauds = len(caught([runs[0]], choose))
        out["by size"].append(
            {
                "a day": per_day,
                "recall": spread(found),
                "fraud among the reviewed": spread(
                    [f * frauds / (size * len(MONTHS)) for f in found]
                ),
                "money": spread([money(r, choose) for r in runs], 0),
            }
        )
    for review in (5, 10, 20):
        for share in (1.0, 0.5):
            out["by cost"].append(
                {
                    "review": review,
                    "share of the limit lost": share,
                    "money": spread([money(r, in_budget, review, share) for r in runs], 0),
                }
            )

    a, b = caught(runs, by_loss), caught(runs, in_budget)
    for name, choose, c in (("by probability", in_budget, b), ("by expected loss", by_loss, a)):
        out["order"][name] = {
            "recall": round(float(c["stopped"].mean()), 4),
            "money": spread([money(r, choose) for r in runs], 0),
        }
    out["order"]["money, difference"] = difference(a, b, "money")
    out["order"]["recall, difference"] = difference(a, b)
    return out


def levers(table, runs: dict) -> dict:
    """What each choice is worth, in money over the five months, everything else as in the main
    setup: LightGBM, trained every month, labels one month late, 200 reviews a day."""
    main = runs["boosting", 1]
    base, every = caught(main, in_budget), {}

    def twice(rows, s):
        return in_budget(rows, s, 2 * metrics.BUDGET)

    every["labels at once instead of one month late"] = (
        caught(runs["boosting", 0], in_budget),
        base,
    )
    every["train every month instead of never"] = (
        base,
        caught(seeds(table, "never", 1), in_budget),
    )
    every["LightGBM instead of logistic regression"] = (
        base,
        caught(runs["logistic", 1], in_budget),
    )
    every["review by expected loss instead of probability"] = (caught(main, by_loss), base)
    every["400 reviews a day instead of 200"] = (caught(main, twice), base)
    out = {name: difference(a, b, "money") for name, (a, b) in every.items()}
    more = REVIEW * metrics.BUDGET * len(MONTHS)  # twice the reviews cost twice as much
    last = out["400 reviews a day instead of 200"]
    out["400 reviews a day instead of 200"] = {k: v - more for k, v in last.items()}
    return out


def calibration(runs: dict) -> dict:
    """Probabilities as they come, and after the correction for a new share of fraud."""
    out = {}
    for delay in (0, 1, 2):
        lines = []
        for i, month in enumerate(MONTHS):
            found = {"raw": [], "corrected": [], "loss raw": [], "loss corrected": []}
            estimate = []
            for r in runs["boosting", delay]:
                rows, p = r.months[month]
                y, note = rows[TARGET].to_numpy(), r.notes[i]
                q = models.correct(p, note["share then"], note["share now, estimated"])
                estimate.append(note["share now, estimated"])
                for name, v in (("raw", p), ("corrected", q)):
                    found[name].append(metrics.ece(y, v))
                    found[f"loss {name}"].append(metrics.log_loss(y, v))
            lines.append(
                {"month": month, "share then": round(note["share then"], 5),
                 "share now, estimated": round(statistics.mean(estimate), 5),
                 "share now": round(float(y.mean()), 5)}
                | {k: round(statistics.mean(v), 5) for k, v in found.items()}
            )  # fmt: skip
        out[str(delay)] = lines
    r = runs["boosting", 1][0]
    y = np.concatenate([rows[TARGET] for rows, _ in r.months.values()])
    p = np.concatenate([s for _, s in r.months.values()])
    out["curve, delay 1"] = [
        {k: round(v, 5) for k, v in b.items()} for b in metrics.curve(y, p, 20)
    ]
    return out


def fairness(runs: list[Scores]) -> dict:
    def per_group(rows, s):
        stopped = np.zeros(len(s), dtype=bool)
        old = (rows[AGE] >= OLD).to_numpy()
        for group in (old, ~old):
            stopped[group] = at_fpr(rows[group], s[group])
        return stopped

    out = {}
    for name, choose in (("one cut", at_fpr), ("one cut per group", per_group)):
        found = {"50 and older": [], "younger": []}
        for r in runs:
            flags = r.flags(choose)
            for group in found:
                false, honest = 0, 0
                for m, (rows, _) in r.months.items():
                    old = (rows[AGE] >= OLD).to_numpy()
                    mine = (old if group == "50 and older" else ~old) & (rows[TARGET] == 0)
                    false, honest = false + flags[m][mine].sum(), honest + mine.sum()
                found[group].append(false / honest)
        c = caught(runs, choose)
        out[name] = {
            "false alarms": {k: spread(v) for k, v in found.items()},
            "recall": round(float(c["stopped"].mean()), 4),
        }
    out["recall, difference"] = difference(caught(runs, per_group), caught(runs, at_fpr))
    rows = pd.concat([rows for rows, _ in runs[0].months.values()])
    old = rows[AGE] >= OLD
    out["share of fraud"] = {
        "50 and older": round(float(rows[TARGET][old].mean()), 5),
        "younger": round(float(rows[TARGET][~old].mean()), 5),
    }
    out["share of applicants of 50 and older"] = round(float(old.mean()), 4)
    return out


def per_thousand(notes: list[dict]) -> float:
    return round(sum(n["score"] for n in notes) / sum(n["scored"] for n in notes) * 1000, 3)


def foundation(table) -> dict:
    """On every fraud and 10,000 honest applications a month; recall at 5% false alarms."""
    out = {}
    for delay in (0, 1, 2):
        new = seeds(table, "foundation", delay)
        same = seeds(table, "boosting, same sample", delay)
        full = seeds(table, "boosting", delay)
        for r in full:  # the same applications
            for m in MONTHS:
                rows, s = r.months[m]
                keep = rows.index.isin(new[0].months[m][0].index)
                r.months[m] = (rows[keep], s[keep])
        stopped = {n: caught(r, at_fpr) for n, r in (("new", new), ("same", same), ("full", full))}
        out[str(delay)] = {
            "TabICLv2": round(float(stopped["new"]["stopped"].mean()), 4),
            "LightGBM, same sample": round(float(stopped["same"]["stopped"].mean()), 4),
            "LightGBM, all of the past": round(float(stopped["full"]["stopped"].mean()), 4),
            "against the same sample": difference(stopped["new"], stopped["same"]),
            "against all of the past": difference(stopped["new"], stopped["full"]),
            "reading, seconds": round(statistics.mean(n["fit"] for n in new[0].notes), 1),
            "seconds for 1,000": per_thousand(new[0].notes),
        }  # fmt: skip
    return out


def controls(whole, table, runs: dict) -> dict:
    mixed = seeds(table, "labels shuffled", 1)
    split = seeds(table, "random split", 1)
    other = stream.shuffled_months(table)
    mix, fewer = "months shuffled", "months shuffled, fewer labels"
    s = {(n, d): caught(seeds(other, n, d), in_budget) for n in (mix, fewer) for d in (1, 2)}
    calm = seeds(other, "months shuffled, never", 1)[0].notes[0]["states"]
    last, before = (data.features(whole[whole[MONTH] == m]) for m in (2, 1))
    moved = last.assign(name_email_similarity=last["name_email_similarity"] * 0.5)
    c = "name_email_similarity"
    return {
        "labels shuffled": {
            "auc": row(mixed)["auc"],
            "recall at 5%": row(mixed)["recall at 5%"],
        },
        "random split": {
            "recall in budget": row(split)["recall in budget"],
            "recall at 5%": row(split)["recall at 5%"],
            "against the split in time": difference(
                caught(split, in_budget), caught(runs["boosting", 1], in_budget)
            ),
        },
        "months shuffled": {
            "highest score psi": round(max(x["score_psi"] for x in calm), 5),
            "highest input psi": round(max(x["input_psi"] for x in calm), 5),
            "older labels": {str(d): difference(s[mix, d], s[fewer, d]) for d in (1, 2)},
        },
        "one input moved": {
            "psi before": round(metrics.psi(before[c], last[c]), 4),
            "psi after": round(metrics.psi(before[c], moved[c]), 4),
        },
    }


def costs(runs: dict) -> dict:
    out = {}
    for name in ("rule", "logistic", "boosting", "weighted"):
        notes = [n for r in runs[name, 1] for n in r.notes]
        last = [n for n in notes if n["month"] == MONTHS[-1]]
        out[name] = {
            "fit, seconds": round(statistics.mean(n["fit"] for n in last), 1),
            "trained on": last[0]["trained on"],
            "seconds for 1,000": per_thousand(notes),
        }
    return out


def main() -> None:
    whole = data.load()
    table = whole[[TARGET, MONTH, LIMIT, AGE]]
    runs = {}
    for delay in stream.DELAYS:
        for name in ("rule", "logistic", "boosting", "weighted", "fewer labels"):
            if (name, delay) not in {("weighted", 0), ("fewer labels", 0)}:
                runs[name, delay] = seeds(table, name, delay)
    later = table[table[MONTH] >= replay.FIRST]
    result = {
        "months": MONTHS,
        "applications": len(later),
        "frauds": int(later[TARGET].sum()),
        "budget": metrics.BUDGET,
        "review": REVIEW,
        "reads": stream.READS,
        "delays": delays(runs),
        "policies": policies(table, runs),
        "alarms": alarms(table),
        "budget and money": budget(runs["boosting", 1]),
        "levers": levers(table, runs),
        "calibration": calibration(runs),
        "fairness": fairness(runs["boosting", 1]),
        "controls": controls(whole, table, runs),
        "costs": costs(runs),
        "foundation": foundation(table),  # last: it cuts the runs of LightGBM that it loads
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "measured.json").write_text(json.dumps(result, indent=1) + "\n")
    print("evals/results/measured.json written")


if __name__ == "__main__":
    main()
