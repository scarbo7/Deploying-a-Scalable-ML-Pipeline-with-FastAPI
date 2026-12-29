import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier

from ml.data import apply_label, process_data
from ml.model import compute_model_metrics, inference, train_model

CAT_FEATURES = ["workclass", "sex"]


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "age": [25, 38, 52, 29, 41, 60, 33, 47],
            "workclass": ["Private", "State-gov", "Private", "State-gov",
                          "Private", "State-gov", "Private", "State-gov"],
            "sex": ["Male", "Female", "Male", "Female",
                    "Female", "Male", "Female", "Male"],
            "salary": ["<=50K", ">50K", ">50K", "<=50K",
                       "<=50K", ">50K", "<=50K", ">50K"],
        }
    )


def test_apply_label():
    """
    apply_label converts a binary prediction into the expected salary string:
    1 becomes ">50K" and 0 becomes "<=50K".
    """
    assert apply_label(np.array([1])) == ">50K"
    assert apply_label(np.array([0])) == "<=50K"


def test_process_data_shapes(sample_data):
    """
    process_data returns a feature matrix with one row per input row and the
    expected number of columns (1 numeric + 2 workclass + 2 sex one-hot
    columns), and a binary label array of the same length.
    """
    X, y, encoder, lb = process_data(
        sample_data, categorical_features=CAT_FEATURES,
        label="salary", training=True
    )
    assert X.shape == (8, 5)
    assert y.shape == (8,)
    assert set(np.unique(y)) == {0, 1}


def test_train_model_uses_expected_algorithm(sample_data):
    """
    train_model returns a fitted GradientBoostingClassifier.
    """
    X, y, _, _ = process_data(
        sample_data, categorical_features=CAT_FEATURES,
        label="salary", training=True
    )
    model = train_model(X, y)
    assert isinstance(model, GradientBoostingClassifier)
    assert hasattr(model, "estimators_")


def test_inference_returns_binary_predictions(sample_data):
    """
    inference returns a numpy array with one 0/1 prediction per input row.
    """
    X, y, _, _ = process_data(
        sample_data, categorical_features=CAT_FEATURES,
        label="salary", training=True
    )
    model = train_model(X, y)
    preds = inference(model, X)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == y.shape
    assert set(np.unique(preds)).issubset({0, 1})


def test_compute_model_metrics():
    """
    compute_model_metrics returns the expected precision, recall and F1 for
    a small hand-checked example (2 true positives, 0 false positives,
    1 false negative).
    """
    y = np.array([1, 0, 1, 1])
    preds = np.array([1, 0, 0, 1])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(2 / 3)
    assert fbeta == pytest.approx(0.8)
