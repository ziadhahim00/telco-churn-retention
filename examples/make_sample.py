"""Write examples/sample_customers.csv: 40 invented customers, not taken from the dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

r = np.random.default_rng(1)
rows = []
for i in range(1, 41):
    net = r.choice(["DSL", "Fiber optic", "No"], p=[.35, .45, .2]); phone = "Yes" if net != "DSL" else r.choice(["Yes", "No"], p=[.8, .2])
    add = {c: "No internet service" if net == "No" else str(r.choice(["Yes", "No"])) for c in
           ("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies")}
    lines = "No phone service" if phone == "No" else str(r.choice(["Yes", "No"]))
    tenure = int(r.integers(0, 73)); contract = str(r.choice(["Month-to-month", "One year", "Two year"], p=[.7, .2, .1] if tenure < 24 else [.3, .3, .4]))
    price = {"DSL": 25, "Fiber optic": 50, "No": 0}[net] + (20 if phone == "Yes" else 0) + 5 * (lines == "Yes") + sum((10 if "Streaming" in k else 5) * (v == "Yes") for k, v in add.items())
    rows.append({"customerID": f"DEMO-{i:03d}", "gender": r.choice(["Female", "Male"]), "SeniorCitizen": int(r.random() < .16), "Partner": r.choice(["Yes", "No"]),
                 "Dependents": r.choice(["Yes", "No"], p=[.3, .7]), "tenure": tenure, "PhoneService": phone, "MultipleLines": lines, "InternetService": net, **add,
                 "Contract": contract, "PaperlessBilling": r.choice(["Yes", "No"]),
                 "PaymentMethod": r.choice(["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]), "MonthlyCharges": float(price)})
pd.DataFrame(rows).to_csv(Path(__file__).with_name("sample_customers.csv"), index=False)
