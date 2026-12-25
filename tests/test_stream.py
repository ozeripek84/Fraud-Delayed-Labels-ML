"""Every kind of job of the experiment, end to end, on invented applications."""

import json
import sys

import measure
import numpy as np
import pandas as pd
import pytest
import stream

from fraud_delayed_labels import data, metrics, models, replay

SMALL = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 20}


@pytest.fixture(autouse=True)
def small(monkeypatch, table, tmp_path):
    settings = {"boosting": {"settings": SMALL, "calendar": True}, "logistic": {"alpha": 1.0}}
    monkeypatch.setattr(models, "tuned", settings.__getitem__)
    monkeypatch.setattr(stream, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(
        data, "load", lambda m=None: table if m is None else table[table[data.MONTH].isin(m)]
    )


@pytest.mark.parametrize("name", [n for n in stream.jobs(False) if n.endswith("|0")])
def test_every_application_of_the_test_gets_one_score(name, monkeypatch, table):
    monkeypatch.setattr(sys, "argv", ["stream", "--only", name])
    stream.main()
    (file,) = stream.CACHE.glob("*.parquet")
    score = pd.read_parquet(file)["score"]
    later = table[table[data.MONTH] >= replay.FIRST]
    assert sorted(score.index) == list(later.index) and score.notna().all()
    assert json.loads(file.with_suffix(".json").read_text())["job"] == name
    y = table.loc[score.index, data.TARGET] if "months" not in name else None
    if y is not None:
        found = metrics.auc(y, score)
        assert 0.35 < found < 0.65 if name.startswith("labels shuffled") else found > 0.7


def test_shares_are_complete_and_do_not_overlap():
    names = list(stream.jobs(False))
    assert sorted(n for k in range(8) for n in names[k::8]) == sorted(names)


def test_the_sample_keeps_the_newest_fraud():
    y = np.r_[np.ones(50), np.zeros(1000), np.ones(50)]
    rows = models.sample(y, 150)
    assert len(rows) == 150 and set(range(1050, 1100)) <= set(rows) and y[rows].sum() == 50


def test_fewer_labels_keep_the_months_of_the_past(table):
    k = replay.known(table, 6, 0)
    less = stream.cut(table, 2, 0)(k, 6)
    assert len(less.y) == (table[data.MONTH] <= 3).sum()
    assert less.x.index.max() > (table[data.MONTH] <= 4).sum()


def test_every_number_of_the_readme_is_measured(monkeypatch, table, tmp_path):
    """From the jobs to measured.json. Random scores are enough here."""
    monkeypatch.setattr(measure, "RESULTS", tmp_path)
    monkeypatch.setattr(measure, "DRAWS", 20)
    monkeypatch.setattr(measure.Scores, "rows", [])
    monkeypatch.setattr(metrics, "BUDGET", 60)
    monkeypatch.setattr(stream, "HONEST", 100)
    monkeypatch.setattr(models, "Foundation", lambda size: models.Rule())
    monkeypatch.setattr(stream, "READS", 300)
    monkeypatch.setattr(stream, "SEEDS", range(2))
    for argv in ([], ["--foundation"]):
        monkeypatch.setattr(sys, "argv", ["stream", *argv])
        stream.main()
    measure.main()
    found = json.loads((tmp_path / "measured.json").read_text())
    later = table[table[data.MONTH] >= replay.FIRST]
    assert found["frauds"] == later[data.TARGET].sum()
    delays = found["delays"]
    parts = delays["cost of the delay"]["2"]
    whole = parts["fewer labels"]["difference"] + parts["older labels"]["difference"]
    assert whole == pytest.approx(parts["all"]["difference"], abs=2e-4)
    assert delays["models"]["rule"]["0"] == delays["models"]["rule"]["2"]  # it never learns
    assert found["policies"]["1"]["never"]["money against never"]["difference"] == 0
    assert set(found["policies"]["2"]) == {p.name for p in replay.POLICIES}
