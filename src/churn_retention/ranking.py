"""Turn risk scores and a contact capacity into a list, and score any ranking at that capacity."""
import math

import numpy as np
import pandas as pd

BAND_EDGES = [0.20, 0.35, 0.50]
BANDS = ["<0.20", "0.20-0.35", "0.35-0.50", ">=0.50"]
CAPACITIES = [0.05, 0.10, 0.20, 0.33]


def list_size(n_customers: int, capacity) -> int:
    """capacity is a share in (0, 1) as a float, or a number of contacts as an int."""
    if isinstance(capacity, (bool, np.bool_)):
        raise ValueError("capacity must be a number")
    if isinstance(capacity, (int, np.integer)):
        if capacity < 0:
            raise ValueError("capacity must not be negative")
        return min(int(capacity), n_customers)
    if not 0 < capacity <= 1:
        raise ValueError("a share must be in (0, 1]")
    return math.floor(capacity * n_customers + 0.5)


def parse_capacity(text: str):
    """'20%' or '0.2' is a share of customers; a whole number such as '500' is a number of contacts."""
    t = text.strip()
    try:
        if t.endswith("%"):
            value = float(t[:-1]) / 100
        elif t.isdigit():
            value = int(t)
            if value == 0:
                raise ValueError
            return value
        else:
            value = float(t)
            if value >= 1:
                raise ValueError
    except ValueError:
        value = None
    if value is None or not 0 < value <= 1:
        raise ValueError(f"capacity {text!r} is not valid. Use a share (20% or 0.2) or a number of contacts (500).")
    return value


def risk_band(score):
    return np.array(BANDS)[np.digitize(score, BAND_EDGES)]


def contact_list(customer_id, score, segment, capacity) -> pd.DataFrame:
    """One unified list, highest risk first. Ties are broken by customer id so the list is reproducible."""
    d = pd.DataFrame({"customer_id": np.asarray(customer_id), "risk_score": np.asarray(score, float),
                      "risk_band": risk_band(np.asarray(score, float)), "segment": np.asarray(segment)})
    if d["customer_id"].duplicated().any():
        raise ValueError("duplicate customer ids")
    if d["risk_score"].isna().any():
        raise ValueError("missing risk scores")
    d = d.sort_values(["risk_score", "customer_id"], ascending=[False, True], kind="stable").reset_index(drop=True)
    d.insert(0, "priority", np.arange(1, len(d) + 1))
    return d.head(list_size(len(d), capacity))


def expected_hits(score, y, n: int) -> float:
    """Churners among the n highest scores. Customers tied at the cut-off count by their expected share."""
    score, y = np.asarray(score, float), np.asarray(y)
    if n <= 0:
        return 0.0
    cut = np.partition(score, len(score) - n)[len(score) - n]
    above, tied = score > cut, score == cut
    return float(y[above].sum() + (n - above.sum()) * y[tied].mean())


def at_capacity(score, y, capacity) -> dict:
    y = np.asarray(y)
    n = list_size(len(y), capacity)
    hits = expected_hits(score, y, n)
    return {"n": n, "hits": hits, "precision": hits / n, "recall": hits / y.sum(), "lift": hits / n / y.mean()}
