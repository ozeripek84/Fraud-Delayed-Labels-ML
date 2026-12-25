import numpy as np
import pandas as pd
import pytest

from fraud_delayed_labels import metrics, models


def test_recall_at_a_share_of_false_alarms():
    y = np.r_[np.zeros(100), np.ones(4)]
    score = np.r_[np.arange(100), [200, 95, 94, 0]]
    assert metrics.recall_at_fpr(y, score) == 0.25  # the cut is at 95, and equal is not over it


def test_the_budget_takes_the_highest():
    assert metrics.picked([0.1, 0.9, 0.5, 0.9], budget=2).tolist() == [False, True, False, True]


def test_psi():
    r = np.random.default_rng(0)
    a = pd.Series(r.normal(size=5000))
    assert metrics.psi(a, pd.Series(r.normal(size=5000))) < 0.01
    assert metrics.psi(a, a + 1) > 0.25
    assert metrics.psi(a, a.where(r.random(5000) > 0.5)) > 0.25  # values that go missing
    kind = pd.Series(pd.Categorical(["x"] * 90 + ["y"] * 10, categories=["x", "y"]))
    other = pd.Series(pd.Categorical(["x"] * 10 + ["y"] * 90, categories=["x", "y"]))
    assert metrics.psi(kind, kind) == 0 and metrics.psi(kind, other) > 1


def test_a_new_share_of_fraud_is_found_without_labels():
    r = np.random.default_rng(1)

    def draw(share, n=200_000):
        y = r.random(n) < share
        x = r.normal(size=n) + 2 * y
        return y, x

    def p(x, share):  # the right probability for this share
        odds = share / (1 - share) * np.exp(2 * x - 2)
        return odds / (1 + odds)

    y, x = draw(0.03)
    found = models.new_share(p(x, 0.01), 0.01)
    assert found == pytest.approx(0.03, abs=0.003)
    np.testing.assert_allclose(models.correct(p(x, 0.01), 0.01, 0.03), p(x, 0.03))
    assert metrics.ece(y, p(x, 0.03)) < metrics.ece(y, p(x, 0.01))
