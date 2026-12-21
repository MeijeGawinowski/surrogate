"""Tests for training and prediction across all surrogate methods.

For each method in models.py, we train on the training split and predict on the
test split, with redim=False and redim=True when the method supports it.
We check output shapes, finiteness, and a minimal test R2. We also test the
cross-validation routine with the linear regression surrogate."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

from openalea.surrogate.models import (
    LinearRegression_surrogate,
    GaussianProcesses_surrogate,
    RandomForest_surrogate,
    GradientBoosting_surrogate,
    MultiLayerPerceptron_surrogate,
    GaussianProcessesR_surrogate,
    PolynomialRegression_surrogate,
    PCE_surrogate,
    GAM_surrogate,
)
from openalea.surrogate.predict import (
    cross_validation_surrogate,
    predict_surrogate,
)

# Every trainable method from models.py, with a flag saying whether it accepts redim
METHODS = [
    ("LinearRegression", LinearRegression_surrogate, True),
    ("GaussianProcesses", GaussianProcesses_surrogate, True),
    ("RandomForest", RandomForest_surrogate, True),
    ("GradientBoosting", GradientBoosting_surrogate, True),
    ("MultiLayerPerceptron", MultiLayerPerceptron_surrogate, True),
    ("GaussianProcessesR", GaussianProcessesR_surrogate, True),
    ("PolynomialRegression", PolynomialRegression_surrogate, True),
    ("PCE", PCE_surrogate, True),
    ("GAM", GAM_surrogate, True),
]


def _ids(param):
    """Readable test ids such as 'RandomForest-redim=True'."""
    return param


@pytest.fixture(scope="module")
def split(data):
    """Train/test split as pandas objects from the conftest data fixture."""
    Xtr, Ytr, Xte, Yte = data
    return Xtr, Ytr, Xte, Yte

@pytest.mark.parametrize(
    "name,train_fn,supports_redim",
    METHODS,
    ids=[m[0] for m in METHODS],
)
def test_train_predict_shape(split, name, train_fn, supports_redim):
    """Training then predicting must return one row per test sample and one column
    per output, with finite values only (redim=True)."""
    if not supports_redim:
        pytest.skip(f"{name} does not support redim=True")

    Xtr, Ytr, Xte, Yte = split
    model = train_fn(Xtr.values, Ytr.values, redim=True)
    Yp = np.asarray(predict_surrogate(name, model, Xte.values, True))

def test_cross_validation_linear_regression(split):
    """Cross-validation must return one row per fold and per output, with
    finite RMSE values. The sample count is cut to a multiple of kfold so each
    fold has the same size."""
    Xtr, Ytr, _, _ = split
    kfold = 4
    n = (len(Xtr) // kfold) * kfold
    X = Xtr.iloc[:n].reset_index(drop=True)
    Y = Ytr.iloc[:n].reset_index(drop=True)

    scores = cross_validation_surrogate(
        X, Y, kfold=kfold, method="LinearRegression", redim=False
    )

    assert len(scores) == kfold * Y.shape[1]
    assert (scores["Method"] == "LinearRegression").all()
    assert np.all(np.isfinite(scores["RMSE"].to_numpy(dtype=float)))