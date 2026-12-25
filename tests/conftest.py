"""Invented applications with the columns of the real data, so that no test needs a download."""

import sys

import numpy as np
import pandas as pd
import pytest

from fraud_delayed_labels import data

sys.path.insert(0, str(data.ROOT / "evals"))
NUMBERS = [
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "credit_risk_score",
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "session_length_in_minutes",
    "keep_alive_session",
    "device_distinct_emails_8w",
]


def invent(rows: int = 4000, seed: int = 0, share: float = 0.1) -> pd.DataFrame:
    """As the publisher writes it: negative numbers for missing values, words for categories."""
    r = np.random.default_rng(seed)
    table = pd.DataFrame({c: r.uniform(0, 100, rows).round(1) for c in NUMBERS})
    table[data.MONTH] = np.sort(r.integers(0, 8, rows))
    table["velocity_4w"] -= 100 * table[data.MONTH]  # the calendar
    for column, values in data.CATEGORIES.items():
        table[column] = r.choice(values, rows)
    fraud = r.random(rows) < share
    table["credit_risk_score"] += 35 * fraud  # AUC 0.79: under the limit of the leak check
    table["name_email_similarity"] -= 35 * fraud
    table["customer_age"] = 10 * r.integers(1, 9, rows)
    table["proposed_credit_limit"] = r.choice([200, 500, 1500], rows)
    table.loc[r.random(rows) < 0.3, "bank_months_count"] = -1
    table.loc[r.random(rows) < 0.3, "intended_balcon_amount"] = -0.7
    table[data.CONSTANT] = 0
    table[data.TARGET] = fraud.astype(int)
    return table


@pytest.fixture(scope="session")
def raw():
    return invent()


@pytest.fixture(scope="session")
def table(raw):
    return data.clean(raw)
