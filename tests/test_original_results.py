"""The reorganised code gives the numbers of the original project (needs the dataset)."""
import inspect

import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from churn_retention.data import _split
from churn_retention.preprocessing import clustering_features
from churn_retention.segmentation import Segmenter
from churn_retention.validation import validate_customers
from conftest import DATA


def test_out_of_fold_scores(train_data, oof):
    assert round(roc_auc_score(train_data[1], oof), 4) == 0.8437
    assert round(f1_score(train_data[1], oof >= 0.35), 4) == 0.6411


def test_segments(train_data):
    s = pd.Series(Segmenter().fit(train_data[0]).predict(train_data[0])).value_counts()
    assert s.to_dict() == {"SH": 1904, "LH": 1752, "SL": 1212, "LL": 766}


def test_segment_names_do_not_depend_on_the_seed(train_data):
    a, b = (Segmenter().fit(train_data[0], seed=s).predict(train_data[0]) for s in (42, 7))
    assert (a == b).mean() > 0.99


def test_churn_is_not_a_clustering_input(train_data):
    assert list(clustering_features(train_data[0])) == ["tenure", "MonthlyCharges", "n_services"]
    assert "y" not in inspect.signature(Segmenter.fit).parameters


def test_split_is_disjoint(dataset):
    *_, train, test = _split(DATA)
    assert len(train) == 5634 and len(test) == 1409 and not set(train) & set(test)


def test_whole_dataset_passes_input_checks(dataset):
    X, _, cid = dataset
    clean, warnings = validate_customers(X.assign(customerID=cid))
    assert len(clean) == 7043 and len(warnings) <= 1
