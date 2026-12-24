"""Metrics at a contact capacity and their confidence intervals."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .ranking import CAPACITIES, at_capacity


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def summary(score, y) -> dict:
    out = {"roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score)}
    for c in CAPACITIES:
        m = at_capacity(score, y, c)
        out.update({f"{k}@{c:g}": m[k] for k in ("precision", "recall", "lift")})
    return out


def paired_bootstrap(scores: dict, y, draws=2000, seed=2026) -> dict:
    """Same resampled customers for every ranking, so differences are paired. Returns {name: {metric: array}}."""
    y, rng = np.asarray(y), np.random.default_rng(seed)
    acc = {k: [] for k in scores}
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        for k, s in scores.items():
            acc[k].append(list(summary(s[i], y[i]).values()))
    names = list(summary(next(iter(scores.values())), y))
    return {k: dict(zip(names, np.array(v).T)) for k, v in acc.items()}
