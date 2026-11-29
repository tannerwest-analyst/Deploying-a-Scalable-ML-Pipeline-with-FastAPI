import pytest
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from ml.model import inference, train_model

def test_split_sizes_and_types(split):
    assert len(split["train"]) + len(split["test"]) == 2000
    assert split["X_train"].shape[1] == split["X_test"].shape[1]
    assert len(split["X_train"]) == len(split["y_train"])
    assert len(split["X_test"]) == len(split["y_test"])
    assert isinstance(split["X_train"], np.ndarray)

def test_model_algorithm(X_train, y_train):
    m = train_model(X_train, y_train)
    assert isinstance(m, RandomForestClassifier)

def test_return_type_shape(X_test, model):
    preds = inference(model, X_test)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (len(X_test),)