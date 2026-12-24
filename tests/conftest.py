from pathlib import Path

import pandas as pd
import pytest

from churn_retention.artifacts import load_bundle
from churn_retention.data import load_dataset, load_train
from churn_retention.training import oof_risk

ROOT = Path(__file__).parents[1]
DATA = ROOT / "data" / "telco_churn.csv"
MODEL = ROOT / "models" / "retention_v1.joblib"
SAMPLE = ROOT / "examples" / "sample_customers.csv"


def _need_data():
    if not DATA.exists():
        pytest.skip("needs the public dataset, see data/README.md")


@pytest.fixture(scope="session")
def dataset():
    _need_data()
    return load_dataset(DATA)


@pytest.fixture(scope="session")
def train_data():
    _need_data()
    return load_train(DATA)


@pytest.fixture(scope="session")
def oof(train_data):
    return oof_risk(train_data[0], train_data[1])


@pytest.fixture(scope="session")
def bundle():
    return load_bundle(MODEL)


@pytest.fixture()
def sample():
    return pd.read_csv(SAMPLE)
