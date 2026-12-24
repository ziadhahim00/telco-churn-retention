"""Input columns and the values the model was trained on."""
ID = "customerID"
NUM = ["tenure", "MonthlyCharges"]
_YN = ["No", "Yes"]
_NET = ["No", "No internet service", "Yes"]
LEVELS = {
    "gender": ["Female", "Male"], "SeniorCitizen": [0, 1], "Partner": _YN, "Dependents": _YN, "PhoneService": _YN,
    "MultipleLines": ["No", "No phone service", "Yes"], "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": _NET, "OnlineBackup": _NET, "DeviceProtection": _NET, "TechSupport": _NET,
    "StreamingTV": _NET, "StreamingMovies": _NET, "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": _YN,
    "PaymentMethod": ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"],
}
CAT = list(LEVELS)
FEATURES = NUM + CAT
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
TRAINING_RANGE = {"tenure": (0, 72), "MonthlyCharges": (18.40, 118.75)}
