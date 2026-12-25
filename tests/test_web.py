"""The model in the browser gives the same numbers as Python."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from fraud_delayed_labels import data, webmodel
from fraud_delayed_labels.data import MONTH, ROOT, TARGET

R = np.random.default_rng(0)


@pytest.fixture(scope="module", params=["invented", "shipped"])
def model(request, table, tmp_path_factory):
    if request.param == "shipped":
        if not webmodel.FILE.exists():
            pytest.skip("web/model.json is not there yet")
        return webmodel.load(), webmodel.FILE
    file = tmp_path_factory.mktemp("web") / "model.json"
    ours = webmodel.train(table, 6, 1)
    file.write_text(json.dumps(ours))
    return ours, file


def anyone(model: dict) -> dict:
    one = {}
    for c, (low, _, high) in model["limits"].items():
        wide = 0.2 * (high - low)
        one[c] = float(R.uniform(low - wide, high + wide)) if R.random() > 0.1 else None
    return one | {c: str(R.choice(words)) for c, words in model["choices"].items()}


def run_js(file, body: str, payload) -> list:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    code = f"""import * as m from "{(ROOT / "web" / "model.js").as_uri()}";import fs from "fs";
      const model = JSON.parse(fs.readFileSync({json.dumps(str(file))}));
      const input = JSON.parse(fs.readFileSync(0));
      console.log(JSON.stringify(input.map((x) => {body})));"""
    r = subprocess.run(
        ["node", "--input-type=module", "-e", code],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_javascript_and_python_agree(model):
    ours, file = model
    people = [anyone(ours) for _ in range(300)]
    theirs = run_js(file, "m.predict(model, x, 100)", people)
    for mine, other in zip([webmodel.predict(ours, x, 100) for x in people], theirs, strict=True):
        assert other["probability"] == pytest.approx(mine["probability"], abs=1e-12)
        assert other["top_share"] == pytest.approx(mine["top_share"], abs=1e-12)
        assert other["review"] == mine["review"]


def test_what_lies_outside_the_training_range_is_named(model):
    ours, file = model
    one = {c: middle for c, (_, middle, _) in ours["limits"].items()}
    odd = one | {"customer_age": ours["limits"]["customer_age"][2] + 1, "income": None}
    assert run_js(file, "m.outside(model, x)", [one, odd]) == [[], ["customer_age"]]


def test_one_and_many_agree_and_the_order_makes_sense(table):
    ours = webmodel.train(table, 6, 1)
    test = table[table[MONTH] == 6]
    many = webmodel.score(ours, data.features(test))
    rows = data.features(test).head(50).astype(object)
    rows = rows.where(rows.notna(), None)[webmodel.NUMBERS + webmodel.WORDS]
    each = [webmodel.predict(ours, r)["probability"] for r in rows.to_dict("records")]
    np.testing.assert_allclose(each, many[:50], atol=1e-6)
    fraud = (test[TARGET] == 1).to_numpy()
    assert many[fraud].mean() > 1.3 * many[~fraud].mean()


def test_the_file_holds_no_rows(model):
    ours, _ = model
    assert set(ours) == {
        "columns", "limits", "choices", "last_month_with_labels", "share_of_fraud", "trees",
        "applications_a_month", "ranks",
    }  # fmt: skip
