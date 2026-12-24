"""Check a customer file before scoring. A bad file stops with every problem listed; nothing is silently repaired."""
import pandas as pd

from .schema import CAT, FEATURES, ID, INTERNET_ADDONS, LEVELS, NUM, TRAINING_RANGE


class InputError(ValueError):
    """The customer file cannot be scored."""


def _rows(mask) -> str:
    r = [str(i + 2) for i in mask.to_numpy().nonzero()[0]]          # line numbers, header = 1
    return f"{len(r)} row(s), lines {', '.join(r[:5])}{', ...' if len(r) > 5 else ''}"


def validate_customers(df: pd.DataFrame):
    """Return (clean frame with customerID and the 18 features, list of warnings) or raise InputError."""
    missing = [c for c in [ID] + FEATURES if c not in df.columns]
    if missing:
        raise InputError("missing column(s): " + ", ".join(missing))
    if df.empty:
        raise InputError("the file has no customers")
    df, errors, warnings = df.reset_index(drop=True), [], []
    out = pd.DataFrame({ID: df[ID].astype("string").str.strip()})
    bad = out[ID].isna() | (out[ID] == "")
    if bad.any():
        errors.append(f"{ID}: empty in {_rows(bad)}")
    dup = out[ID].duplicated(keep=False) & ~bad
    if dup.any():
        errors.append(f"{ID}: duplicated in {_rows(dup)}")

    for c in NUM:
        v = pd.to_numeric(df[c], errors="coerce")
        bad = v.isna() | v.isin([float("inf"), float("-inf")]) | (v < 0 if c == "tenure" else v <= 0)
        if c == "tenure":
            bad |= v.notna() & (v % 1 != 0)
        if bad.any():
            rule = "must be a whole number of months, 0 or more" if c == "tenure" else "must be a number above 0"
            errors.append(f"{c}: {rule}; {_rows(bad)}")
        lo, hi = TRAINING_RANGE[c]
        far = ~bad & ~v.between(lo, hi)
        if far.any():
            warnings.append(f"{c}: outside the training range {lo:g}-{hi:g}, so scores are extrapolated; {_rows(far)}")
        out[c] = v

    for c in CAT:
        if c == "SeniorCitizen":
            v = pd.to_numeric(df[c], errors="coerce")
        else:
            v = df[c].astype("string").str.strip().astype(object)
        bad = ~v.isin(LEVELS[c])
        if bad.any():
            errors.append(f"{c}: allowed values are {', '.join(map(str, LEVELS[c]))}; {_rows(bad)}")
        out[c] = v

    no_net = out["InternetService"] == "No"
    for c in INTERNET_ADDONS:
        bad = no_net != (out[c] == "No internet service")
        if bad.any():
            errors.append(f"{c}: does not agree with InternetService; {_rows(bad)}")
    bad = (out["PhoneService"] == "No") != (out["MultipleLines"] == "No phone service")
    if bad.any():
        errors.append(f"MultipleLines: does not agree with PhoneService; {_rows(bad)}")
    if errors:
        raise InputError("\n".join(errors))
    return out.astype({"tenure": int, "MonthlyCharges": float, "SeniorCitizen": int, ID: str}), warnings
