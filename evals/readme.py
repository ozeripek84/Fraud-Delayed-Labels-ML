"""Writes the tables, the charts and every number of the README and the model card from
evals/results/. With --check it changes nothing and stops if a number on the page is not the one
that was measured.

uv run python evals/readme.py [--check]
"""

import json
import re
import sys

import charts

from fraud_delayed_labels.data import ROOT

RESULTS = ROOT / "evals" / "results"
PAGES = [ROOT / "README.md", ROOT / "docs" / "MODEL_CARD.md"]
MODELS = {
    "rule": "One rule",
    "logistic": "Logistic regression",
    "boosting": "LightGBM",
    "weighted": "LightGBM, past weighted to look like the newest month",
}


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def points(d: dict) -> str:
    """A difference in recall, in points, with its interval."""
    a, b, c = (100 * d[k] for k in ("difference", "low", "high"))
    text = f"{a:+.2f} ({b:+.2f} to {c:+.2f})"
    return text if shown(d) else text + ", not shown"


def shown(d: dict) -> bool:
    return d["low"] > 0 or d["high"] < 0


def thousands(v: float) -> str:
    return f"{v / 1000:,.0f}k"


def gain(d: dict) -> str:
    if d["low"] == d["high"] == 0:
        return "the same"
    a, b, c = (d[k] / 1000 for k in ("difference", "low", "high"))
    text = f"{a:+,.0f}k ({b:+,.0f}k to {c:+,.0f}k)"
    return text if shown(d) else text + ", not shown"


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def delay_table(m: dict) -> str:
    d = m["delays"]
    rows = []
    for key, name in MODELS.items():
        cells = []
        for delay in ("0", "1", "2"):
            found = d["models"][key].get(delay)
            cells.append(pct(found["recall in budget"]["mean"]) if found else "as LightGBM")
        same = d["models"][key]["1"]
        against = d["against LightGBM"].get(key, {}).get("1")
        rows.append(
            [name, *cells, pct(same["recall at 5%"]["mean"]), points(against) if against else ""]
        )
    head = ["Model, trained again every month", "Labels at once", "1 month late", "2 months late"]
    return table([*head, "At 5% false alarms, 1 month late", "Against LightGBM, points"], rows)


def cost_of_delay(m: dict) -> str:
    c = m["delays"]["cost of the delay"]
    return table(
        ["Labels arrive", "Recall lost or won, points", "because there are fewer",
         "because they are older"],
        [
            [f"{n} month{'s' * (n > 1)} late", points(c[k]["all"]), points(c[k]["fewer labels"]),
             points(c[k]["older labels"])]
            for k, n in (("1", 1), ("2", 2))
        ],
    )  # fmt: skip


def policy_table(m: dict, delay: str) -> str:
    rows = []
    for name, p in m["policies"][delay].items():
        rows.append(
            [name, f"{p['trainings']['mean']:.1f}".removesuffix(".0"),
             f"{p['seconds']['mean']:.0f} s",
             pct(p["recall in budget"]["mean"]), thousands(p["money"]["mean"]),
             "" if name == "never" else gain(p["money against never"])]
        )  # fmt: skip
    return table(
        ["Train again", "Trainings", "Time", "Recall in budget", "Money saved", "More than never"],
        rows,
    )  # fmt: skip


def budget_table(m: dict) -> str:
    return table(
        ["Reviews a day", "Fraud caught", "Reviews that find fraud", "Money saved"],
        [
            [b["a day"], pct(b["recall"]["mean"]), pct(b["fraud among the reviewed"]["mean"]),
             thousands(b["money"]["mean"])]
            for b in m["budget and money"]["by size"]
        ],
    )  # fmt: skip


def money_table(m: dict) -> str:
    return table(
        ["A review costs", "Share of the limit that is lost", "Money saved"],
        [
            [b["review"], f"{100 * b['share of the limit lost']:.0f}%",
             thousands(b["money"]["mean"])]
            for b in m["budget and money"]["by cost"]
        ],
    )  # fmt: skip


def timeline(m: dict) -> str:
    rows = []
    for a in m["alarms"]:
        s, i, d = (a[f"{k}, known at the start"] for k in ("score psi", "input psi", "drop"))
        rows.append(
            [a["month"], pct(a["recall in budget"]),
             pct(m["policies"]["1"]["every month"]["by month"][len(rows)]),
             "just trained" if s is None else f"{s:.3f}" + (" **rings**" if s > 0.1 else ""),
             "just trained" if i is None else f"{i:.2f}",
             "not yet" if d is None else f"{100 * d:+.1f}" + (" **rings**" if d >= 0.03 else ""),
             f"{a['alarms with a fixed cut']:,}", pct(a["share of fraud"])]
        )  # fmt: skip
    return table(
        ["Month", "Recall, never trained again", "Recall, trained every month",
         "PSI of the scores, at its start",
         "Highest PSI of an input", "Known drop of the result, points (minus: it rose)",
         "Alarms with a cut that never moves",
         "Fraud"], rows,
    )  # fmt: skip


def lever_table(m: dict) -> str:
    rows = sorted(m["levers"].items(), key=lambda i: -i[1]["difference"])
    return table(["Choice", "Money over five months"], [[k, gain(d)] for k, d in rows])


def calibration_table(m: dict) -> str:
    rows = []
    for c in m["calibration"]["1"]:
        rows.append(
            [c["month"], pct(c["share then"]), pct(c["share now, estimated"]), pct(c["share now"]),
             f"{c['raw']:.4f}", f"{c['corrected']:.4f}"]
        )  # fmt: skip
    return table(
        ["Month", "Fraud in training", "Estimated without labels", "What it was", "ECE",
         "ECE, corrected"], rows,
    )  # fmt: skip


def fairness_table(m: dict) -> str:
    f = m["fairness"]
    return table(
        ["Cut", "False alarms, 50 and older", "False alarms, younger", "Fraud caught"],
        [
            [name, *(pct(f[k]["false alarms"][g]["mean"]) for g in ("50 and older", "younger")),
             pct(f[k]["recall"])]
            for k, name in (("one cut", "one for all"), ("one cut per group", "one per group"))
        ],
    )  # fmt: skip


def foundation_table(m: dict) -> str:
    rows = []
    for delay, f in m["foundation"].items():
        rows.append(
            [delay, pct(f["TabICLv2"]), pct(f["LightGBM, same sample"]),
             pct(f["LightGBM, all of the past"]), points(f["against the same sample"]),
             points(f["against all of the past"])]
        )  # fmt: skip
    return table(
        ["Months late", "TabICLv2", "LightGBM, same rows", "LightGBM, all rows",
         "TabICLv2 against the same rows", "against all rows"], rows,
    )  # fmt: skip


def pilot_table(m: dict) -> str:
    return table(
        ["Model", "Rows read", "Recall at 5%", "AUC", "Reads or trains, s", "1,000 answers, s",
         "Memory, GB"],
        [[p["model"], f"{p['rows read']:,}", pct(p["recall at 5%"]), f"{p['auc']:.3f}",
          p["fit, seconds"], p["score 1,000, seconds"],
          p["peak memory, GB"] if p["model"] == "TabICLv2" or not i else ""]
         for i, p in enumerate(m["pilot"])],
    )  # fmt: skip


def cost_table(m: dict) -> str:
    rows = [
        [MODELS[k], f"{c['trained on']:,}", c["fit, seconds"], c["seconds for 1,000"]]
        for k, c in m["costs"].items()
    ]
    f = m["foundation"]["1"]
    rows.append(["TabICLv2", f"{m['reads']:,}", f["reading, seconds"], f["seconds for 1,000"]])
    head = ["Model", "Rows of the last training", "Training, s", "1,000 answers, s"]
    return table(head, rows)


TABLES = {
    "delays": delay_table,
    "cost of the delay": cost_of_delay,
    "policies, 1 month late": lambda m: policy_table(m, "1"),
    "policies, 2 months late": lambda m: policy_table(m, "2"),
    "budget": budget_table,
    "money": money_table,
    "timeline": timeline,
    "levers": lever_table,
    "calibration": calibration_table,
    "fairness": fairness_table,
    "foundation": foundation_table,
    "pilot": pilot_table,
    "costs": cost_table,
}
SHOW = {
    "pct": pct,
    "points": points,
    "gain": gain,
    "k": thousands,
    "n": lambda v: f"{v:,}",
    "f1": lambda v: f"{v:.1f}",
    "f2": lambda v: f"{v:.2f}",
    "f3": lambda v: f"{v:.3f}",
    "f4": lambda v: f"{v:.4f}",
}


def value(m: dict, path: str) -> str:
    """'delays/models/boosting/1/recall in budget/mean:pct' is one number of the results."""
    path, how = path.rsplit(":", 1)
    for step in path.split("/"):
        m = m[int(step)] if isinstance(m, list) else m[step]
    return SHOW[how](m)


def fill(page: str, m: dict) -> str:
    def block(found) -> str:
        return f"<!-- table {found[1]} -->\n{TABLES[found[1]](m)}\n<!-- /table -->"

    page = re.sub(r"<!-- table (.+?) -->\n.*?<!-- /table -->", block, page, flags=re.S)
    return re.sub(
        r"<!--=(.+?)-->.*?<!--/-->", lambda f: f"<!--={f[1]}-->{value(m, f[1])}<!--/-->", page
    )


def results() -> dict:
    m = json.loads((RESULTS / "measured.json").read_text())
    for name in ("pilot", "shipped", "tuning"):
        m[name] = json.loads((RESULTS / f"{name}.json").read_text())
    return m


def main() -> None:
    m, wrong = results(), []
    for name, svg in charts.draw(m).items():
        file = ROOT / "docs" / name
        if not file.exists() or file.read_text() != svg:
            wrong.append(name)
            if "--check" not in sys.argv:
                file.write_text(svg)
    for page in PAGES:
        old = page.read_text()
        new = fill(old, m)
        if old != new:
            wrong.append(page.name)
            if "--check" not in sys.argv:
                page.write_text(new)
    if "--check" in sys.argv and wrong:
        raise SystemExit(f"Not the measured numbers: {', '.join(wrong)}")
    print("changed: " + ", ".join(wrong) if wrong else "every number is the measured one")


if __name__ == "__main__":
    main()
