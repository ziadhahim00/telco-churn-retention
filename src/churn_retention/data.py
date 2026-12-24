"""Load the public dataset and recreate the original split (80/20, stratified, seed 42)."""
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .schema import FEATURES, ID

SEED = 42
DEFAULT_PATH = Path("data") / "telco_churn.csv"
# Hash of the content without line endings: the IBM (LF) and Kaggle (CRLF) files both match.
CONTENT_SHA256 = "3d5c233415c1b42bdea7172c73e620819f507f0a8294bc2337a1d8a8877feef0"


def content_sha256(path) -> str:
    lines = Path(path).read_bytes().strip().split(b"\n")
    return hashlib.sha256(b"\n".join(x.rstrip() for x in lines)).hexdigest()


def load_dataset(path=DEFAULT_PATH):
    """Return (X, y, customer_id) for all 7,043 customers."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for the download command.")
    if content_sha256(path) != CONTENT_SHA256:
        raise ValueError(f"{path} is not the expected version of the dataset. See data/README.md.")
    df = pd.read_csv(path)
    return df[FEATURES], (df["Churn"] == "Yes").astype(int), df[ID]


def _split(path):
    X, y, cid = load_dataset(path)
    train, test = train_test_split(X.index, test_size=0.20, stratify=y, random_state=SEED)
    return X, y, cid, train, test


def load_train(path=DEFAULT_PATH):
    X, y, cid, train, _ = _split(path)
    return X.loc[train], y.loc[train], cid.loc[train]


def load_test(path=DEFAULT_PATH):
    """Held-out customers. Used by analysis/05_final_evaluation.py only, never for a modelling choice."""
    X, y, cid, _, test = _split(path)
    return X.loc[test], y.loc[test], cid.loc[test]


def folds(seed: int = SEED) -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
