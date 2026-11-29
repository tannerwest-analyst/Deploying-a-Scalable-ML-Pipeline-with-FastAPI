from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import train_model

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "census.csv"

CAT_FEATURES = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]


@pytest.fixture(scope="session")
def data():
    return pd.read_csv(DATA_PATH).sample(n=2000, random_state=26)


@pytest.fixture(scope="session")
def split(data):
    train, test = train_test_split(data, test_size=0.2, random_state=26)
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label="salary", training=True
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=CAT_FEATURES, label="salary",
        training=False, encoder=encoder, lb=lb,
    )
    return {
        "train": train, "test": test,
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "encoder": encoder, "lb": lb,
    }


@pytest.fixture
def X_train(split):
    return split["X_train"].copy()

@pytest.fixture
def X_test(split):
    return split["X_test"].copy()

@pytest.fixture
def y_train(split):
    return split["y_train"].copy()

@pytest.fixture
def y_test(split):
    return split["y_test"].copy()

@pytest.fixture(scope="session")
def model(split):
    return train_model(split["X_train"], split["y_train"])