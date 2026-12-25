"""uv run fraud train | predict | monitor | serve"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import data, metrics, product


def applications(args) -> pd.DataFrame:
    if args.file:
        return data.clean(pd.read_csv(args.file))
    return data.load([args.month])


def train(args) -> None:
    table = data.load(list(range(args.month)))
    ours = product.train(table, args.month, args.delay)
    product.save(ours, args.model)
    about = {
        k: v for k, v in ours.about.items() if k not in ("inputs", "limits", "watch", "scores")
    }
    print(json.dumps(about, indent=1))


def predict(args) -> None:
    ours, table = product.load(args.model), applications(args)
    p = ours.score(data.features(table) if data.TARGET in table else table)
    out = pd.DataFrame({"row": table.index, "probability": p, "review": p >= ours.about["cut"]})
    out.to_csv(args.out or sys.stdout, index=False, float_format="%.6f")
    print(f"{len(out)} applications, {int(out['review'].sum())} to review", file=sys.stderr)


def monitor(args) -> None:
    ours = product.load(args.model)
    months = sorted({args.month - ours.about["delay"], args.month})
    print(json.dumps(product.monitor(ours, data.load(months), args.month), indent=1))


def gate(args) -> None:
    """Red when the model is worse than it was."""
    ours, table = product.load(args.model), data.load([args.month])
    y = table[data.TARGET].to_numpy()
    score = ours.score(data.features(table))
    found = float(y[metrics.picked(score, ours.about["budget"])].sum() / y.sum())
    print(f"recall within the budget in month {args.month}: {found:.4f}, floor {args.floor}")
    if found < args.floor:
        raise SystemExit("The model is worse than the floor.")


def serve(args) -> None:
    import uvicorn

    from .service import create

    uvicorn.run(create(args.model), host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="fraud", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name: str, run, text: str) -> argparse.ArgumentParser:
        p = commands.add_parser(name, help=text)
        p.set_defaults(run=run)
        p.add_argument("--model", type=Path, default=product.FOLDER, help="folder of the model")
        return p

    p = add("train", train, "train as a bank could at the start of a month")
    p.add_argument("--month", type=int, default=7, choices=range(2, 9))
    p.add_argument("--delay", type=int, default=1, choices=range(3), help="months until a label")
    p = add("predict", predict, "score the applications of a file or of a month")
    p.add_argument("file", nargs="?", type=Path, help="CSV with the columns of the publisher")
    p.add_argument("--month", type=int, default=7, choices=range(8))
    p.add_argument("--out", type=Path, help="CSV file for the scores; the screen if left out")
    p = add("monitor", monitor, "drift, alarms and the newest known result")
    p.add_argument("--month", type=int, default=7, choices=range(8))
    p = add("gate", gate, "stop if the recall is under a floor")
    p.add_argument("--month", type=int, default=7, choices=range(8))
    p.add_argument("--floor", type=float, required=True)
    p = add("serve", serve, "start the service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    args.run(args)
