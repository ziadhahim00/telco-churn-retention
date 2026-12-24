"""Capacity evaluation, supervised vs unsupervised comparison, risk x segment matrix."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import hypergeom
from sklearn.metrics import log_loss, roc_auc_score

from churn_retention.data import folds, load_train
from churn_retention.evaluation import paired_bootstrap, summary, wilson
from churn_retention.preprocessing import clustering_features
from churn_retention.ranking import BANDS, CAPACITIES, at_capacity, list_size, risk_band
from churn_retention.rules import oof_rule_b, rule_a
from churn_retention.schema import CAT
from churn_retention.segmentation import NAMES, ORDER, Segmenter
from churn_retention.training import oof_risk, risk_model

OUT = Path(__file__).parents[1] / "results" / "cross_validation"
X, y, cid = load_train()
yv, N, base = y.to_numpy(), len(y), y.mean()
risk = oof_risk(X, y)
seg = Segmenter().fit(X).predict(X)

# fold-fitted segments for everything that uses churn rates or adds the segment to the model
seg_ho, seg_rate, with_seg, three = np.empty(N, "U2"), np.zeros(N), np.zeros(N), np.zeros(N)
U = clustering_features(X)
for tr, va in folds().split(X, y):
    sg = Segmenter().fit(X.iloc[tr])
    a, b = sg.predict(X.iloc[tr]), sg.predict(X.iloc[va])
    seg_ho[va] = b
    seg_rate[va] = pd.Series(b).map(pd.Series(yv[tr]).groupby(a).mean()).to_numpy()
    with_seg[va] = risk_model(cat=CAT + ["seg"]).fit(X.iloc[tr].assign(seg=a), yv[tr]).predict_proba(X.iloc[va].assign(seg=b))[:, 1]
    three[va] = risk_model(list(U), []).fit(U.iloc[tr], yv[tr]).predict_proba(U.iloc[va])[:, 1]

scores = {"Risk model": risk, "Rule B (lookup table)": oof_rule_b(X, y), "Rule A (contract, tenure)": rule_a(X),
          "Segment churn rate only": seg_rate, "Diagnostic: 3 clustering variables": three,
          "Diagnostic: risk model + segment": with_seg}
# one process per ranking; the shared seed gives every ranking the same resampled customers
boot = {k: v for d in Parallel(3)(delayed(paired_bootstrap)({k: s}, yv) for k, s in scores.items()) for k, v in d.items()}
q = lambda a: np.percentile(a, [2.5, 97.5])

rows, diffs, overall = [], [], []
for c in CAPACITIES:
    n = list_size(N, c)
    lo, hi = hypergeom(N, yv.sum(), n).ppf([.025, .975])
    rows.append(dict(method="Random", capacity=c, contacts=n, churners=n * base, precision=base, precision_lo=lo / n, precision_hi=hi / n,
                     recall=n / N, recall_lo=lo / yv.sum(), recall_hi=hi / yv.sum(), lift=1.0, lift_lo=lo / n / base, lift_hi=hi / n / base))
for k, s in scores.items():
    m = summary(s, yv)
    overall.append(dict(method=k, roc_auc=m["roc_auc"], roc_auc_lo=q(boot[k]["roc_auc"])[0], roc_auc_hi=q(boot[k]["roc_auc"])[1],
                        pr_auc=m["pr_auc"], pr_auc_lo=q(boot[k]["pr_auc"])[0], pr_auc_hi=q(boot[k]["pr_auc"])[1]))
    for c in CAPACITIES:
        r = dict(method=k, capacity=c, contacts=list_size(N, c), churners=at_capacity(s, yv, c)["hits"])
        for w in ("precision", "recall", "lift"):
            r[w] = m[f"{w}@{c:g}"]
            r[w + "_lo"], r[w + "_hi"] = q(boot[k][f"{w}@{c:g}"])
        rows.append(r)
        if k != "Risk model":
            for w in ("precision", "recall"):
                d = boot["Risk model"][f"{w}@{c:g}"] - boot[k][f"{w}@{c:g}"]
                diffs.append(dict(comparison=f"Risk model minus {k}", metric=w, capacity=c,
                                  difference=summary(risk, yv)[f"{w}@{c:g}"] - m[f"{w}@{c:g}"], lo=q(d)[0], hi=q(d)[1]))
    if k != "Risk model":
        d = boot["Risk model"]["roc_auc"] - boot[k]["roc_auc"]
        diffs.append(dict(comparison=f"Risk model minus {k}", metric="roc_auc", capacity=np.nan,
                          difference=summary(risk, yv)["roc_auc"] - m["roc_auc"], lo=q(d)[0], hi=q(d)[1]))
pd.DataFrame(rows).to_csv(OUT / "capacity_metrics.csv", index=False, float_format="%.6f")
pd.DataFrame(diffs).to_csv(OUT / "paired_differences.csv", index=False, float_format="%.6f")
pd.DataFrame(overall).to_csv(OUT / "ranking_overall.csv", index=False, float_format="%.6f")

part = []
for s in range(100, 120):                              # 20 other fold partitions: refitting variation
    a, b = summary(oof_risk(X, y, s), yv), summary(oof_rule_b(X, y, s), yv)
    part += [dict(seed=s, capacity=c, risk=a[f"precision@{c:g}"], rule_b=b[f"precision@{c:g}"]) for c in CAPACITIES]
P = pd.DataFrame(part); P["difference"] = P.risk - P.rule_b
G = P.groupby("capacity")[["risk", "rule_b", "difference"]].agg(["mean", "min", "max"])
G.columns = ["_".join(c) for c in G.columns]
G.to_csv(OUT / "partition_range.csv", float_format="%.6f")

# risk x segment matrix, by fixed band and by position in the unified list
D = pd.DataFrame({"segment": seg, "band": risk_band(risk), "y": yv, "risk": risk})
D["rank"] = D.risk.rank(ascending=False, method="first")
tiers = ["top 5%", "5-10%", "10-20%", "20-33%", "not contacted"]
D["tier"] = np.array(tiers)[np.digitize(D["rank"], [list_size(N, c) + 1 for c in CAPACITIES])]
def matrix(col, levels):
    r = []
    for s in ORDER:
        for l in levels:
            z = D[(D.segment == s) & (D[col] == l)].y
            lo, hi = wilson(z.sum(), len(z))
            r.append(dict(segment=s, **{col: l}, customers=len(z), churners=int(z.sum()), churn_rate=z.mean() if len(z) else np.nan, lo=lo, hi=hi, interpret=len(z) >= 30))
    return pd.DataFrame(r)
matrix("band", BANDS).to_csv(OUT / "matrix_segment_band.csv", index=False, float_format="%.6f")
matrix("tier", tiers).to_csv(OUT / "matrix_segment_tier.csv", index=False, float_format="%.6f")

rng, within = np.random.default_rng(2026), []
for s in ORDER:
    z = D[D.segment == s]; a, p = z.y.to_numpy(), z.risk.to_numpy(); b = []
    for _ in range(1000):
        i = rng.integers(0, len(a), len(a)); b.append(roc_auc_score(a[i], p[i]))
    r = dict(segment=s, name=NAMES[s], customers=len(z), share=len(z) / N, churners=int(a.sum()), churn_rate=a.mean(), share_of_churners=a.sum() / yv.sum(),
             mean_risk=p.mean(), auc_within=roc_auc_score(a, p), auc_lo=q(b)[0], auc_hi=q(b)[1])
    for c in CAPACITIES:
        on = z["rank"] <= list_size(N, c)
        r[f"list_share@{c:g}"], r[f"recall@{c:g}"] = on.sum() / list_size(N, c), z.y[on].sum() / a.sum()
    within.append(r)
pd.DataFrame(within).to_csv(OUT / "segment_summary.csv", index=False, float_format="%.6f")

null = log_loss(yv, np.full(N, base))
eta = sum(len(z) * (z.risk.mean() - risk.mean()) ** 2 for _, z in D.groupby("segment")) / ((risk - risk.mean()) ** 2).sum()
info = {"n": N, "churners": int(yv.sum()), "base_rate": base, "oof_auc": roc_auc_score(yv, risk),
        "deviance_explained_risk_model": 1 - log_loss(yv, risk) / null, "deviance_explained_segment_only": 1 - log_loss(yv, seg_rate) / null,
        "deviance_explained_risk_plus_segment": 1 - log_loss(yv, with_seg) / null,
        "share_of_risk_score_variance_between_segments": eta, "heldout_segment_agreement": float((seg == seg_ho).mean()),
        "heldout_churn_rate_by_segment": pd.Series(yv).groupby(seg_ho).mean().to_dict()}
(OUT / "link_summary.json").write_text(json.dumps(info, indent=2))
