"""Final evaluation of the frozen model and policy on the held-out customers."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import hypergeom
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score

from churn_retention.artifacts import load_bundle, manifest_path
from churn_retention.data import load_test, load_train
from churn_retention.evaluation import paired_bootstrap, summary, wilson
from churn_retention.prediction import predict_risk
from churn_retention.ranking import BANDS, CAPACITIES, at_capacity, list_size, risk_band
from churn_retention.rules import rule_a, rule_b
from churn_retention.segmentation import NAMES, ORDER

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results" / "final_test"
MODEL = ROOT / "models" / "retention_v1.joblib"
if (OUT / "summary.json").exists() and "--verify" not in sys.argv:
    sys.exit("The final evaluation has already been run. Use --verify to recompute it and compare with the stored files.")

bundle = load_bundle(MODEL)
Xtr, ytr, _ = load_train()
X, y, _ = load_test()
yv, N, base = y.to_numpy(), len(y), y.mean()
risk, seg = predict_risk(bundle, X), bundle["segmenter"].predict(X)
rates = ytr.groupby(bundle["segmenter"].predict(Xtr)).mean()
scores = {"Risk model": risk, "Rule B (lookup table)": rule_b(Xtr, ytr, X), "Rule A (contract, tenure)": rule_a(X),
          "Segment churn rate only": pd.Series(seg).map(rates).to_numpy()}
boot = {k: v for d in Parallel(3)(delayed(paired_bootstrap)({k: s}, yv) for k, s in scores.items()) for k, v in d.items()}
q = lambda a: tuple(np.percentile(a, [2.5, 97.5]))
point = {k: summary(s, yv) for k, s in scores.items()}

rows, diffs = [], []
for c in CAPACITIES:
    n = list_size(N, c); lo, hi = hypergeom(N, yv.sum(), n).ppf([.025, .975])
    rows.append(dict(method="Random", capacity=c, contacts=n, churners=n * base, precision=base, precision_lo=lo / n, precision_hi=hi / n,
                     recall=n / N, recall_lo=lo / yv.sum(), recall_hi=hi / yv.sum(), lift=1.0, lift_lo=lo / n / base, lift_hi=hi / n / base))
for k, s in scores.items():
    for c in CAPACITIES:
        r = dict(method=k, capacity=c, contacts=list_size(N, c), churners=at_capacity(s, yv, c)["hits"])
        for w in ("precision", "recall", "lift"):
            r[w] = point[k][f"{w}@{c:g}"]; r[w + "_lo"], r[w + "_hi"] = q(boot[k][f"{w}@{c:g}"])
        rows.append(r)
    if k != "Risk model":
        for m in [f"precision@{c:g}" for c in CAPACITIES] + [f"recall@{c:g}" for c in CAPACITIES] + ["roc_auc", "pr_auc"]:
            lo, hi = q(boot["Risk model"][m] - boot[k][m])
            diffs.append(dict(comparison=f"Risk model minus {k}", metric=m, difference=point["Risk model"][m] - point[k][m], lo=lo, hi=hi))
overall = [dict(method=k, **{f"{m}{e}": v for m in ("roc_auc", "pr_auc") for e, v in zip(("", "_lo", "_hi"), (point[k][m], *q(boot[k][m])))}) for k in scores]

D = pd.DataFrame({"segment": seg, "band": risk_band(risk), "y": yv, "risk": risk}); D["rank"] = D.risk.rank(ascending=False, method="first")
cells, segs = [], []
for s in ORDER:
    z = D[D.segment == s]; lo, hi = wilson(z.y.sum(), len(z))
    r = dict(segment=s, name=NAMES[s], customers=len(z), churners=int(z.y.sum()), churn_rate=z.y.mean(), lo=lo, hi=hi, training_churn_rate=rates[s], auc_within=roc_auc_score(z.y, z.risk))
    for c in CAPACITIES:
        on = z["rank"] <= list_size(N, c); r[f"list_share@{c:g}"], r[f"recall@{c:g}"] = on.sum() / list_size(N, c), z.y[on].sum() / z.y.sum()
    segs.append(r)
    for b in BANDS:
        t = z[z.band == b].y; lo, hi = wilson(t.sum(), len(t))
        cells.append(dict(segment=s, band=b, customers=len(t), churners=int(t.sum()), churn_rate=t.mean() if len(t) else np.nan, lo=lo, hi=hi, interpret=len(t) >= 30))
cal = []
for g, i in enumerate(np.array_split(np.argsort(risk, kind="stable"), 5), 1):
    lo, hi = wilson(yv[i].sum(), len(i)); cal.append(dict(group=g, customers=len(i), predicted=risk[i].mean(), observed=yv[i].mean(), lo=lo, hi=hi))

main = next(d for d in diffs if d["metric"] == "precision@0.2" and "Rule B" in d["comparison"])
info = {"model_sha256": json.loads(manifest_path(MODEL).read_text())["sha256"], "customers": N, "churners": int(yv.sum()), "base_rate": base,
        "main_question": {**{k: main[k] for k in ("difference", "lo", "hi")}, "confirmed": bool(main["lo"] > 0)}, "brier": brier_score_loss(yv, risk),
        "original_threshold_0.35": {"precision": precision_score(yv, risk >= .35), "recall": recall_score(yv, risk >= .35)}}
files = {"capacity_metrics.csv": rows, "paired_differences.csv": diffs, "ranking_overall.csv": overall, "segment_summary.csv": segs, "matrix_segment_band.csv": cells, "calibration.csv": cal}
text = {k: pd.DataFrame(v).to_csv(index=False, float_format="%.6f") for k, v in files.items()} | {"summary.json": json.dumps(info, indent=2) + "\n"}
if "--verify" in sys.argv:
    bad = [k for k, v in text.items() if (OUT / k).read_text() != v]
    sys.exit(f"differs from the stored result: {bad}" if bad else 0)
OUT.mkdir(parents=True, exist_ok=True)
for k, v in text.items():
    (OUT / k).write_text(v)
print("main question:", info["main_question"])
