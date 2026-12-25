"""The time machine: at the start of a month a model may only use what a bank would know then."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import metrics
from .data import MONTH, TARGET, features

FIRST = 3  # months before it were used to choose the settings
LAST = 7
SCORE_DRIFT = 0.1
INPUT_DRIFT = 0.25
DROP = 0.03


@dataclass
class Known:
    """What is known at the start of a month."""

    x: pd.DataFrame  # applications whose labels have arrived
    y: np.ndarray
    recent: pd.DataFrame  # the newest applications, one month more than the delay, without labels


def known(table: pd.DataFrame, month: int, delay: int) -> Known:
    last = month - 1 - delay
    if last < 0:
        raise ValueError(f"No label has arrived before month {month} with a delay of {delay}.")
    past = table[table[MONTH] <= last]
    recent = table[(table[MONTH] < month) & (table[MONTH] >= month - 1 - max(delay - 1, 0))]
    return Known(features(past), past[TARGET].to_numpy(), features(recent))


@dataclass
class Policy:
    """When to train again. `drift` and `drop` look at what is known at the start of the month."""

    name: str
    asks: Callable[["State"], bool]


@dataclass
class State:
    month: int
    score_psi: float  # last month against the month before the training
    input_psi: float  # the input that moved most
    drop: float | None  # reference minus the newest result that is known; None: not known yet


POLICIES = [
    Policy("never", lambda s: False),
    Policy("every month", lambda s: True),
    Policy("when the scores drift", lambda s: s.score_psi > SCORE_DRIFT),
    Policy("when the result drops", lambda s: s.drop is not None and s.drop >= DROP),
]


@dataclass
class Played:
    scores: dict[int, np.ndarray] = field(default_factory=dict)
    trained: list[int] = field(default_factory=list)
    states: list[State] = field(default_factory=list)


def play(
    table: pd.DataFrame,
    policy: Policy,
    delay: int,
    fit,
    reference: float,
    budget: int = metrics.BUDGET,
) -> Played:
    """fit(known, month) returns a function from inputs to scores. The state is written down for
    every month, also when nobody asks for it."""
    months = {m: table[table[MONTH] == m] for m in range(LAST + 1)}
    inputs = {m: features(t) for m, t in months.items()}
    played = Played()
    model, trained_at, before, results = None, None, None, {}
    for month in range(FIRST, LAST + 1):
        if model is None:
            again = True
        else:
            newest = month - 1 - delay  # its labels have just arrived
            state = State(
                month,
                metrics.psi(before, model(inputs[month - 1])),
                max(
                    metrics.psi(inputs[trained_at - 1][c], inputs[month - 1][c])
                    for c in inputs[month]
                ),
                reference - results[newest] if newest >= trained_at else None,  # this model's own
            )
            played.states.append(state)
            again = policy.asks(state)
        if again:
            model, trained_at = fit(known(table, month, delay), month), month
            before = model(inputs[month - 1])
            played.trained.append(month)
        score = model(inputs[month])
        y = months[month][TARGET].to_numpy()
        played.scores[month] = score
        results[month] = (
            y[metrics.picked(score, budget)].sum() / y.sum()
        )  # the bank learns it later
    return played
