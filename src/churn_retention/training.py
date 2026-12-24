"""Risk model definition and training. The settings are frozen for version 1.0.0."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from .data import folds
from .preprocessing import risk_preprocessor
from .schema import CAT, FEATURES, NUM
from .segmentation import Segmenter


def risk_model(num=NUM, cat=CAT) -> Pipeline:
    return Pipeline([("prep", risk_preprocessor(num, cat)), ("model", LogisticRegression(C=0.01, max_iter=5000))])


def oof_risk(X, y, seed=42, num=NUM, cat=CAT) -> np.ndarray:
    """Out-of-fold scores: each customer is scored by a model that did not see that customer."""
    return cross_val_predict(risk_model(num, cat), X, y, cv=folds(seed), method="predict_proba")[:, 1]


def train(X, y) -> dict:
    """Fit both parts. Churn is given to the risk model only."""
    return {"risk_model": risk_model().fit(X[FEATURES], y), "segmenter": Segmenter().fit(X)}
