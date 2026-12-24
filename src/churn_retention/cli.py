"""Command line: `churn-retention prioritise` scores a customer file, `churn-retention train` rebuilds the model."""
import argparse
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .artifacts import DEFAULT_MODEL, load_bundle, save_bundle
from .data import DEFAULT_PATH, load_train
from .prediction import prioritise
from .ranking import list_size, parse_capacity
from .schema import ID
from .training import train
from .validation import validate_customers


def _prioritise(a):
    capacity, out = parse_capacity(a.capacity), Path(a.output)
    if out.exists() and not a.force:
        raise FileExistsError(f"{out} already exists. Use --force to replace it.")
    if not out.parent.is_dir():
        raise FileNotFoundError(f"folder {out.parent} does not exist")
    raw = pd.read_csv(a.input, dtype={ID: "string"})
    customers, warnings = validate_customers(raw)
    if "Churn" in raw.columns:
        gone = raw["Churn"].astype("string").str.strip().str.lower().eq("yes").fillna(False).to_numpy(bool)
        customers = customers[~gone]
        warnings.append(f"Churn column found: {gone.sum()} customer(s) marked Yes were left out, the column was not used for scoring")
        if customers.empty:
            raise ValueError("no active customers left to score")
    result = prioritise(load_bundle(a.model), customers, capacity)
    result.to_csv(out, index=False, float_format="%.4f")
    for w in warnings:
        print("warning:", w, file=sys.stderr)
    print(f"{len(customers):,} active customers scored, {list_size(len(customers), capacity):,} listed in {out}")


def _train(a):
    if Path(a.model).exists() and not a.force:
        raise FileExistsError(f"{a.model} already exists. Use --force to replace it.")
    X, y, _ = load_train(a.data)
    m = save_bundle(train(X, y), a.model, training_rows=len(X), training_churners=int(y.sum()))
    print(f"saved {a.model} (sha256 {m['sha256'][:12]}...)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="churn-retention", description="Rank active customers by churn risk for a retention team.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prioritise", help="score a CSV of active customers and write the contact list")
    q.add_argument("--input", required=True, help="CSV with customerID and the 18 model features")
    q.add_argument("--capacity", required=True, help="share of customers (20%% or 0.2) or number of contacts (500)")
    q.add_argument("--output", required=True, help="CSV to write")
    q.add_argument("--model", default=DEFAULT_MODEL)
    q.add_argument("--force", action="store_true", help="replace the output file if it exists")
    q.set_defaults(run=_prioritise)
    t = sub.add_parser("train", help="rebuild the model from the public dataset")
    t.add_argument("--data", default=DEFAULT_PATH)
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--force", action="store_true", help="replace the model if it exists")
    t.set_defaults(run=_train)
    a = p.parse_args(argv)
    try:
        a.run(a)
    except (ValueError, OSError, RuntimeError, pd.errors.ParserError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
