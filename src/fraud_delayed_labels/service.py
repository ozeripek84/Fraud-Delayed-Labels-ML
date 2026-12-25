"""A small service: one application in, a probability and a decision out. It counts what it sees,
so that drift shows before the labels arrive.

uv run fraud serve
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, create_model

from . import metrics, product, replay
from .data import CATEGORIES

ENOUGH = 500  # with fewer applications the drift is noise
FLAGS = {
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "keep_alive_session",
}
# what an application can be at all; what the training data held is in the model's limits
RANGES = {"income": (0, 1), "name_email_similarity": (0, 1), "customer_age": (18, 120)}
SIGNED = {"credit_risk_score", "velocity_6h"}  # may be negative
OPTIONAL = {
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
    "intended_balcon_amount",
}


def application(inputs: list[str]) -> type[BaseModel]:
    fields = {}
    for name in inputs:
        if name in CATEGORIES:
            fields[name] = (Literal[tuple(CATEGORIES[name])], ...)
        elif name in FLAGS:
            fields[name] = (Literal[0, 1], ...)
        else:
            low, high = RANGES.get(name, (None if name in SIGNED else 0, None))
            kind = float | None if name in OPTIONAL else float
            default = None if name in OPTIONAL else ...
            fields[name] = (kind, Field(default, ge=low, le=high, allow_inf_nan=False))
    return create_model("Application", __config__=ConfigDict(extra="forbid"), **fields)


class Answer(BaseModel):
    probability: float
    review: bool
    raised_by: list[str]
    outside_training_range: list[str]


def frame(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    for c in table:
        if c in CATEGORIES:
            table[c] = pd.Categorical(table[c], categories=CATEGORIES[c])
        else:
            table[c] = table[c].astype("float32")
    return table


def create(folder: Path = product.FOLDER) -> FastAPI:
    ours = product.load(folder)
    about = ours.about
    Application = application(about["inputs"])
    seen = {c: np.zeros(len(w["counts"])) for c, w in about["watch"].items()}
    scores = np.zeros(len(about["scores"]["counts"]))
    total = {"applications": 0, "stopped": 0}
    app = FastAPI(title="Fraud score", description="A portfolio project. Not financial advice.")

    @app.get("/health")
    def health() -> dict:
        keys = ("month", "delay", "trained on", "last month with labels", "cut")
        return {"status": "ok"} | {k: about[k] for k in keys}

    @app.post("/score")
    async def score(one: Application) -> Answer:  # async: one at a time, so the counts are right
        row = one.model_dump()
        x = frame([row])
        p = ours.score(x)
        for c, w in about["watch"].items():
            seen[c] += metrics.counts(x[c], w["cuts"])
        scores[:] += metrics.counts(p, about["scores"]["cuts"])
        stop = bool(p[0] >= about["cut"])
        total["applications"] += 1
        total["stopped"] += stop
        return Answer(
            probability=float(p[0]),
            review=stop,
            raised_by=ours.reasons(x)[0],
            outside_training_range=ours.outside(row),
        )

    @app.get("/monitor")
    async def monitor() -> dict:
        n = total["applications"]
        if n < ENOUGH:
            return total | {"drift": f"not judged before {ENOUGH} applications"}
        drift = metrics.moved(about["scores"]["counts"], scores)
        moved = {c: metrics.moved(about["watch"][c]["counts"], s) for c, s in seen.items()}
        return total | {
            "stopped, share": round(total["stopped"] / n, 4),
            "score psi": round(drift, 4),
            "score alarm": drift > replay.SCORE_DRIFT,
            "inputs that moved": {
                c: round(v, 4) for c, v in moved.items() if v > replay.INPUT_DRIFT
            },
        }

    return app
