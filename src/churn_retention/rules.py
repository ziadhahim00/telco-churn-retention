"""Business rules the risk model is compared with."""
import numpy as np
import pandas as pd

from .data import folds

TENURE_EDGES = [-1, 6, 12, 24, 48, 72]


def rule_a(X) -> np.ndarray:
    """Month-to-month first, shortest tenure first. Nothing is learned from churn."""
    return (X["Contract"] == "Month-to-month").to_numpy() * 1000.0 - X["tenure"].to_numpy()


def _cell(X):
    return (X["Contract"] + "|" + pd.cut(X["tenure"], TENURE_EDGES).astype(str) + "|" + X["InternetService"]).to_numpy()


def rule_b(X_train, y_train, X) -> np.ndarray:
    """Churn rate per contract x tenure band x internet type, learned on the training rows."""
    y_train = np.asarray(y_train)
    rate = pd.Series(y_train).groupby(_cell(X_train)).mean()
    return pd.Series(_cell(X)).map(rate).fillna(y_train.mean()).to_numpy()


def oof_rule_b(X, y, seed=42) -> np.ndarray:
    out = np.zeros(len(X))
    for tr, va in folds(seed).split(X, y):
        out[va] = rule_b(X.iloc[tr], y.iloc[tr], X.iloc[va])
    return out
