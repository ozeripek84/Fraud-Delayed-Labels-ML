"""The time machine must not know the future."""

import numpy as np
import pandas as pd
import pytest

from fraud_delayed_labels import replay
from fraud_delayed_labels.data import MONTH, TARGET


@pytest.fixture
def small_table():
    r = np.random.default_rng(0)
    n = 8 * 400
    month = np.repeat(np.arange(8), 400)
    return pd.DataFrame({TARGET: r.random(n) < 0.2, MONTH: month, "a": month * 1000 + r.random(n)})


@pytest.mark.parametrize(("delay", "last", "recent"), [(0, 4, {4}), (1, 3, {4}), (2, 2, {3, 4})])
def test_only_labels_that_have_arrived(small_table, delay, last, recent):
    k = replay.known(small_table, 5, delay)
    assert k.x["a"].max() // 1000 == last and len(k.y) == 400 * (last + 1)
    assert set(k.recent["a"] // 1000) == recent
    assert {TARGET, MONTH}.isdisjoint({*k.x, *k.recent})


def test_no_label_yet(small_table):
    with pytest.raises(ValueError, match="No label"):
        replay.known(small_table, 1, 1)


def test_policies(small_table):
    def fit(known, month):
        return lambda x: (x["a"] % 1000).to_numpy()  # never moves, and knows nothing about fraud

    played = [
        replay.play(small_table, p, 1, fit, reference=1.0, budget=50) for p in replay.POLICIES
    ]
    assert [p.trained for p in played] == [[3], [3, 4, 5, 6, 7], [3], [3, 5, 7]]
    assert [s.drop is None for s in played[0].states] == [True, False, False, False]
    assert all(s.input_psi > replay.INPUT_DRIFT for s in played[0].states)
