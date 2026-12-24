"""Feature preparation for the risk model and for the segments."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import CAT, NUM

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies"]


def risk_preprocessor(num=NUM, cat=CAT) -> ColumnTransformer:
    """Standardise numbers, one-hot encode categories. Always fitted inside a pipeline, on training rows only."""
    steps = [("num", StandardScaler(), list(num))]
    if cat:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat)))
    return ColumnTransformer(steps)


def clustering_features(X):
    """tenure, MonthlyCharges and number of services (1-9). Churn is not an input."""
    U = X[["tenure", "MonthlyCharges"]].copy()
    U["n_services"] = (X[SERVICES] == "Yes").sum(axis=1) + (X["InternetService"] != "No").astype(int)
    return U
