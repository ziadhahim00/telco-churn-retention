"""Stability and description of the unchanged K-Means segments."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples

from churn_retention.data import load_train
from churn_retention.preprocessing import clustering_features
from churn_retention.segmentation import NAMES, ORDER, Segmenter

OUT = Path(__file__).parents[1] / "results" / "cross_validation"
X, y, _ = load_train()
ref = Segmenter().fit(X); lab = ref.predict(X)
U = clustering_features(X); Z = ref.scaler.transform(U)
Ks = range(2, 9); base = {k: KMeans(k, n_init=10, random_state=42).fit(Z).labels_ for k in Ks}

def one(b):
    i = np.random.default_rng(b).integers(0, len(X), len(X))
    ari = [adjusted_rand_score(base[k], KMeans(k, n_init=10, random_state=b).fit(Z[i]).predict(Z)) for k in Ks]
    s = Segmenter().fit(X.iloc[i], seed=b); new = s.predict(X)
    jac = [((new == c) & (lab == c)).sum() / ((new == c) | (lab == c)).sum() for c in ORDER]
    cen = pd.DataFrame(s.scaler.inverse_transform(s.km.cluster_centers_), index=s.codes).loc[ORDER].to_numpy()
    return ari, jac, cen
R = Parallel(2)(delayed(one)(b) for b in range(100))
A = np.array([r[0] for r in R]); J = np.array([r[1] for r in R]); C = np.array([r[2] for r in R])
pd.DataFrame({"K": list(Ks), "ari_mean": A.mean(0), "ari_p5": np.percentile(A, 5, 0), "ari_min": A.min(0)}).to_csv(OUT / "kmeans_stability_by_k.csv", index=False, float_format="%.6f")
sil = silhouette_samples(Z, lab)
rows = []
for j, s in enumerate(ORDER):
    m = lab == s; x, u = X[m], U[m]; lo, hi = np.percentile(C[:, j], [2.5, 97.5], axis=0)
    rows.append(dict(segment=s, name=NAMES[s], customers=int(m.sum()), silhouette=sil[m].mean(), jaccard_mean=J[:, j].mean(), jaccard_min=J[:, j].min(),
        tenure=u.tenure.mean(), tenure_lo=lo[0], tenure_hi=hi[0], tenure_p10=u.tenure.quantile(.1), tenure_median=u.tenure.median(), tenure_p90=u.tenure.quantile(.9),
        share_over_12m=(u.tenure > 12).mean(), share_over_24m=(u.tenure > 24).mean(), charges=u.MonthlyCharges.mean(), charges_lo=lo[1], charges_hi=hi[1],
        services=u.n_services.mean(), month_to_month=(x.Contract == "Month-to-month").mean(), fibre=(x.InternetService == "Fiber optic").mean(),
        no_internet=(x.InternetService == "No").mean(), churn_rate=y[m].mean()))
pd.DataFrame(rows).to_csv(OUT / "segment_profiles.csv", index=False, float_format="%.6f")
inside = []
for s in ORDER:
    for col in ("Contract", "InternetService", "TechSupport", "PaymentMethod"):
        for lv, z in y[lab == s].groupby(X.loc[lab == s, col]):
            inside.append(dict(segment=s, feature=col, level=lv, customers=len(z), churn_rate=z.mean()))
pd.DataFrame(inside).to_csv(OUT / "segment_inside_rates.csv", index=False, float_format="%.6f")
seeds = [adjusted_rand_score(lab, Segmenter().fit(X, seed=s).predict(X)) for s in range(30)]
(OUT / "kmeans_seed_stability.json").write_text(json.dumps({"seeds": 30, "ari_min": min(seeds), "ari_mean": float(np.mean(seeds)), "corr_charges_services": float(U.corr().loc["MonthlyCharges", "n_services"])}, indent=2))
