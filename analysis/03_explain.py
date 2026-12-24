"""Importance of feature groups and calibration of the unchanged risk model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from churn_retention.data import folds, load_train
from churn_retention.evaluation import wilson
from churn_retention.ranking import at_capacity
from churn_retention.schema import CAT, NUM
from churn_retention.segmentation import ORDER, Segmenter
from churn_retention.training import oof_risk, risk_model

OUT = Path(__file__).parents[1] / "results" / "cross_validation"
GROUPS = {"Tenure": ["tenure"], "Contract": ["Contract"],
          "Internet, phone, streaming and price": ["MonthlyCharges", "InternetService", "PhoneService", "MultipleLines", "StreamingTV", "StreamingMovies"],
          "Security, backup and support add-ons": ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"],
          "Billing and payment": ["PaperlessBilling", "PaymentMethod"],
          "Demographics": ["gender", "SeniorCitizen", "Partner", "Dependents"]}
assert sorted(sum(GROUPS.values(), [])) == sorted(NUM + CAT)
X, y, _ = load_train(); yv = y.to_numpy(); risk = oof_risk(X, y)
fits = [(risk_model().fit(X.iloc[a], y.iloc[a]), b) for a, b in folds().split(X, y)]
full = risk_model().fit(X, y); names = [n.split("__")[1] for n in full[0].get_feature_names_out()]
coef = pd.Series(full[-1].coef_[0], names); T = pd.DataFrame(full[0].transform(X), columns=names)
rng, rows = np.random.default_rng(2026), []
b_auc = roc_auc_score(yv, risk); b_p = at_capacity(risk, yv, .20)["precision"]
for g, cols in GROUPS.items():
    d = []
    for _ in range(10):                                 # columns of a group are shuffled together, in held-out rows
        s = np.zeros(len(X))
        for m, va in fits:
            Q = X.iloc[va].copy(); Q[cols] = Q[cols].iloc[rng.permutation(len(va))].to_numpy(); s[va] = m.predict_proba(Q.astype(X.dtypes))[:, 1]
        d.append((b_auc - roc_auc_score(yv, s), b_p - at_capacity(s, yv, .20)["precision"]))
    drop = oof_risk(X, y, num=[c for c in NUM if c not in cols], cat=[c for c in CAT if c not in cols])
    mine = [n for n in names if any(n == c or n.startswith(c + "_") for c in cols)]
    rows.append(dict(group=g, features=", ".join(cols), permutation_auc_drop=np.mean(d, 0)[0], permutation_auc_sd=np.std(d, 0, ddof=1)[0], permutation_p20_drop=np.mean(d, 0)[1],
                     refit_auc_drop=b_auc - roc_auc_score(yv, drop), refit_p20_drop=b_p - at_capacity(drop, yv, .20)["precision"], logodds_contribution_sd=(T[mine] * coef[mine]).sum(axis=1).std()))
pd.DataFrame(rows).sort_values("permutation_auc_drop", ascending=False).to_csv(OUT / "feature_groups.csv", index=False, float_format="%.6f")
coef.rename("coefficient").rename_axis("encoded_feature").sort_values().to_csv(OUT / "coefficients.csv", float_format="%.6f")

def cal(p, t, bins=10):
    r = []
    for z in np.array_split(np.argsort(p, kind="stable"), bins):
        lo, hi = wilson(t[z].sum(), len(z)); r.append(dict(customers=len(z), predicted=p[z].mean(), observed=t[z].mean(), lo=lo, hi=hi))
    return pd.DataFrame(r)
C = cal(risk, yv); C.insert(0, "decile", range(1, 11)); C.to_csv(OUT / "calibration_deciles.csv", index=False, float_format="%.6f")
lo = np.log(risk / (1 - risk)).reshape(-1, 1); m = LogisticRegression(C=1e8, max_iter=5000).fit(lo, yv)
seg = Segmenter().fit(X).predict(X)
(OUT / "calibration_summary.json").write_text(json.dumps({"brier": brier_score_loss(yv, risk), "brier_base_rate_only": yv.mean() * (1 - yv.mean()),
    "ece_10_bins": float((C.customers * (C.predicted - C.observed).abs()).sum() / len(yv)), "slope": float(m.coef_[0, 0]), "intercept": float(m.intercept_[0]), "mean_predicted": risk.mean(), "observed": yv.mean(),
    "by_segment": {s: {"predicted": risk[seg == s].mean(), "observed": yv[seg == s].mean()} for s in ORDER}}, indent=2))
