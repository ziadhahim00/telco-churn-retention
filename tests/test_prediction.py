import json
import shutil

import numpy as np
import pandas as pd
import pytest

from churn_retention import artifacts, cli
from churn_retention.prediction import predict_risk, prioritise
from churn_retention.segmentation import ORDER
from churn_retention.training import train
from churn_retention.validation import validate_customers
from conftest import DATA, MODEL, SAMPLE


def test_scores_are_probabilities_and_row_independent(bundle, sample):
    X, _ = validate_customers(sample)
    p = predict_risk(bundle, X)
    assert ((p > 0) & (p < 1)).all()
    assert np.allclose(p[::-1], predict_risk(bundle, X.iloc[::-1])) and np.isclose(p[3], predict_risk(bundle, X.iloc[[3]])[0])


def test_list_is_ordered_by_risk_and_complete(bundle, sample):
    X, _ = validate_customers(sample)
    out = prioritise(bundle, X, 0.25)
    assert len(out) == 10 and out.risk_score.is_monotonic_decreasing and out.priority.tolist() == list(range(1, 11))
    assert out.risk_score.min() >= np.sort(predict_risk(bundle, X))[-10] - 1e-12
    assert set(out.segment) <= set(ORDER) and out.notna().all().all()


def test_saved_model_equals_fresh_training(bundle, train_data):
    X, y, _ = train_data
    fresh = train(X, y)
    assert np.allclose(predict_risk(bundle, X), predict_risk(fresh, X), atol=1e-12)
    assert (bundle["segmenter"].predict(X) == fresh["segmenter"].predict(X)).all()


def test_changed_or_mismatched_model_is_refused(tmp_path):
    m = tmp_path / MODEL.name
    shutil.copy(MODEL, m)
    info = json.loads(artifacts.manifest_path(MODEL).read_text())
    artifacts.manifest_path(m).write_text(json.dumps(info | {"scikit_learn": "0.0"}))
    with pytest.raises(RuntimeError, match="scikit-learn"):
        artifacts.load_bundle(m)
    artifacts.manifest_path(m).write_text(json.dumps(info))
    m.write_bytes(m.read_bytes() + b"x")
    with pytest.raises(ValueError, match="manifest"):
        artifacts.load_bundle(m)


def run(*args):
    return cli.main(["prioritise", "--model", str(MODEL), *map(str, args)])


def test_cli_writes_the_list(tmp_path, capsys):
    out = tmp_path / "list.csv"
    assert run("--input", SAMPLE, "--capacity", "20%", "--output", out) == 0
    assert len(pd.read_csv(out)) == 8 and "40 active customers scored, 8 listed" in capsys.readouterr().out
    assert run("--input", SAMPLE, "--capacity", "5", "--output", out) == 2            # no silent overwrite
    assert "already exists" in capsys.readouterr().err and len(pd.read_csv(out)) == 8
    assert run("--input", SAMPLE, "--capacity", "5", "--output", out, "--force") == 0 and len(pd.read_csv(out)) == 5


def test_cli_leaves_out_customers_who_already_churned(tmp_path, sample, capsys):
    src, out = tmp_path / "in.csv", tmp_path / "out.csv"
    sample.assign(Churn=["Yes"] * 10 + ["No"] * 30).to_csv(src, index=False)
    assert run("--input", src, "--capacity", "100%", "--output", out) == 0
    assert len(pd.read_csv(out)) == 30 and "10 customer(s) marked Yes" in capsys.readouterr().err


def test_cli_reports_errors_without_writing(tmp_path, sample, capsys):
    src, out = tmp_path / "in.csv", tmp_path / "out.csv"
    sample.drop(columns="Contract").to_csv(src, index=False)
    assert run("--input", src, "--capacity", "20%", "--output", out) == 2 and "Contract" in capsys.readouterr().err
    assert run("--input", tmp_path / "none.csv", "--capacity", "20%", "--output", out) == 2
    assert run("--input", SAMPLE, "--capacity", "2.5", "--output", out) == 2
    (tmp_path / "empty.csv").write_text("")
    assert run("--input", tmp_path / "empty.csv", "--capacity", "20%", "--output", out) == 2
    assert not out.exists()


def test_customer_ids_keep_leading_zeros(tmp_path, sample):
    src, out = tmp_path / "in.csv", tmp_path / "out.csv"
    sample.assign(customerID=[f"{i:05d}" for i in range(40)]).to_csv(src, index=False)
    assert run("--input", src, "--capacity", "100%", "--output", out) == 0
    assert pd.read_csv(out, dtype=str).customer_id.str.len().eq(5).all()


def test_train_does_not_replace_the_released_model(train_data, capsys):
    before = MODEL.read_bytes()
    assert cli.main(["train", "--data", str(DATA), "--model", str(MODEL)]) == 2
    assert "already exists" in capsys.readouterr().err and MODEL.read_bytes() == before
