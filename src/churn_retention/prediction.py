"""Score customers with a trained bundle and return the contact list."""
import pandas as pd

from .ranking import contact_list
from .schema import FEATURES, ID
from .segmentation import NAMES

# Ideas only: the data holds no past contacts, so none of these has been shown to reduce churn.
CONTACT_IDEAS = {
    "SH": "Personal call: technical-support check, then contract options",
    "SL": "Low-cost message: getting-started help and an easy way to ask for support",
    "LH": "Specialist call: plan review and renewal",
    "LL": "No proactive contact; normal service",
}


def predict_risk(bundle: dict, customers: pd.DataFrame):
    return bundle["risk_model"].predict_proba(customers[FEATURES])[:, 1]


def prioritise(bundle: dict, customers: pd.DataFrame, capacity) -> pd.DataFrame:
    """customers: validated frame of active customers. The list is ordered by risk alone."""
    out = contact_list(customers[ID], predict_risk(bundle, customers), bundle["segmenter"].predict(customers), capacity)
    out["segment_name"] = out["segment"].map(NAMES)
    out["contact_idea_untested"] = out["segment"].map(CONTACT_IDEAS)
    return out
