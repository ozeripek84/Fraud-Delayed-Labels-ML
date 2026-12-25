"""The shipped model: what it refuses, what it says, and what the monitor sees."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_delayed_labels import cli, data, leaks, models, product, service

SMALL = {
    "settings": {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 20},
    "calendar": False,
}


@pytest.fixture(scope="module")
def folder(table, tmp_path_factory):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(models, "tuned", lambda name: SMALL)
        folder = tmp_path_factory.mktemp("model")
        product.save(product.train(table, 6, 1, budget=60), folder)
    return folder


@pytest.fixture
def client(folder):
    return TestClient(service.create(folder))


@pytest.fixture
def one(table, folder):
    row = data.features(table).iloc[-1][product.load(folder).about["inputs"]]
    row = {k: None if pd.isna(v) else v if isinstance(v, str) else float(v) for k, v in row.items()}
    flags = {k: int(row[k]) % 2 for k in service.FLAGS}
    # tame, so that every single change below is the only thing that can be refused
    return row | flags | {"income": 0.5, "name_email_similarity": 0.5, "customer_age": 40.0}


def test_a_saved_model_gives_the_same_scores(table, folder):
    x = data.features(table)
    ours = product.load(folder)
    again = models.Boosting(**SMALL).fit(
        x[table[data.MONTH] <= 4], table[data.TARGET][table[data.MONTH] <= 4]
    )
    np.testing.assert_allclose(ours.score(x), again.score(x), rtol=1e-6)
    newest = x[table[data.MONTH] == 5]  # the cut fits the budget in the newest month
    assert (ours.score(newest) >= ours.about["cut"]).sum() >= 60
    assert (ours.score(newest) > ours.about["cut"]).sum() < 60


def test_an_input_that_knows_the_future_stops_the_training(table, monkeypatch):
    monkeypatch.setattr(models, "tuned", lambda name: SMALL)
    r = np.random.default_rng(0)
    fraud = (table[data.TARGET] == 1).to_numpy()
    complaint = np.where(fraud, r.random(len(table)) < 0.8, r.random(len(table)) < 0.01)
    with pytest.raises(ValueError, match="complaint_filed"):
        product.train(table.assign(complaint_filed=complaint.astype("float32")), 6, 1)


def test_a_word_that_knows_the_future_is_caught_too(table):
    x = data.features(table)
    word = pd.Categorical(np.where(table[data.TARGET] == 1, "closed", "open"))
    with pytest.raises(ValueError, match="account_state"):
        leaks.check(x.assign(account_state=word), table[data.TARGET])
    leaks.check(data.features(table).drop(columns="credit_risk_score"), table[data.TARGET])


def test_the_monitor_rings_when_an_input_is_moved(table, folder):
    ours = product.load(folder)
    calm = product.monitor(ours, table, 6)
    assert calm["score alarm"] is False and calm["inputs that moved"] == {}
    broken = table.assign(credit_risk_score=table["credit_risk_score"] + 60)
    rings = product.monitor(ours, broken, 6)
    assert list(rings["inputs that moved"]) == ["credit_risk_score"] and rings["score alarm"]


def test_the_result_is_only_told_when_the_labels_are_new(table, folder):
    ours = product.load(folder)
    assert product.monitor(ours, table, 5)["recall in budget"] is None  # month 4: trained on it
    later = product.monitor(ours, table, 6)
    assert later["labels arrived for month"] == 5 and later["recall in budget"] > 0.2


def test_the_service_answers_and_counts(client, one):
    r = client.post("/score", json=one)
    assert r.status_code == 200, r.text
    answer = r.json()
    assert 0 < answer["probability"] < 1 and len(answer["raised_by"]) <= 3
    assert client.get("/monitor").json()["applications"] == 1
    assert client.get("/health").json()["last month with labels"] == 4


def test_the_service_gives_the_score_of_the_model(client, one, folder):
    ours = product.load(folder)
    p = client.post("/score", json=one).json()["probability"]
    assert p == pytest.approx(float(ours.score(service.frame([one]))[0]))


@pytest.mark.parametrize(
    "change",
    [
        {"customer_age": 7},
        {"income": "a lot"},
        {"housing_status": "ZZ"},
        {"phone_home_valid": 2},
        {"proposed_credit_limit": -5},
        {"fraud_bool": 1},
        {"customer_age": None},
    ],
)
def test_the_service_refuses_what_no_application_can_be(client, one, change):
    assert client.post("/score", json=one | change).status_code == 422
    assert client.get("/monitor").json()["applications"] == 0


def test_the_service_warns_outside_the_training_range(client, one):
    asked = [client.post("/score", json=one | c) for c in ({}, {"proposed_credit_limit": 90_000})]
    before, after = (set(r.json()["outside_training_range"]) for r in asked)
    assert after - before == {"proposed_credit_limit"}


def test_the_highest_value_of_the_training_data_is_inside(table, monkeypatch):
    monkeypatch.setattr(models, "tuned", lambda name: SMALL)
    share = table["income"].clip(upper=90) / 100
    ours = product.train(table.assign(income=share.astype("float32")), 6, 1)
    assert ours.outside({"income": 0.9}) == [] and ours.outside({"income": 0.91}) == ["income"]


def test_the_service_sees_drift(client, one, monkeypatch):
    monkeypatch.setattr(service, "ENOUGH", 20)
    for _ in range(20):  # twenty times the same application is not a month of a bank
        client.post("/score", json=one)
    seen = client.get("/monitor").json()
    assert seen["score alarm"] and "housing_status" in seen["inputs that moved"]


def test_the_commands(table, raw, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(models, "tuned", lambda name: SMALL)
    monkeypatch.setattr(data, "load", lambda m: table[table[data.MONTH].isin(m)])

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["fraud", *map(str, argv), "--model", tmp_path / "m"])
        sys.argv = [str(a) for a in sys.argv]
        cli.main()
        return capsys.readouterr().out

    with pytest.raises(SystemExit, match="Train one first"):
        run("predict")
    assert json.loads(run("train"))["last month with labels"] == 5
    assert json.loads(run("monitor"))["labels arrived for month"] == 6
    file = tmp_path / "new.csv"
    raw.drop(columns=[data.TARGET, data.MONTH]).tail(50).to_csv(file, index=False)
    assert len(run("predict", file).splitlines()) == 51
    run("gate", "--floor", 0.5)
    with pytest.raises(SystemExit, match="worse"):
        run("gate", "--floor", 1.01)
