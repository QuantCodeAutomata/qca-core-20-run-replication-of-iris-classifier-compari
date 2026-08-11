"""Tests for src/classifiers.py.

Verifies that ``get_classifiers`` returns exactly the five expected estimators,
that each can fit and predict on a small iris-like dataset, and that the SVM
and XGBoost classifiers expose ``predict_proba`` with the correct output shape.

All data uses sklearn's bundled Iris dataset — no disk I/O.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from src.classifiers import get_classifiers


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

def _iris_split(test_size: float = 0.3, random_state: int = 42):
    """Return a stratified train/test split of the sklearn Iris dataset."""
    iris = load_iris()
    return train_test_split(
        iris.data, iris.target,
        test_size=test_size,
        random_state=random_state,
        stratify=iris.target,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_get_classifiers_returns_all():
    """get_classifiers must return a dict with exactly five entries whose keys
    match the paper's classifier names."""
    clfs = get_classifiers()

    assert len(clfs) == 5, f"Expected 5 classifiers, got {len(clfs)}"

    expected_names = {"Decision Tree", "Random Forest", "SVM", "KNN", "XGBoost"}
    assert set(clfs.keys()) == expected_names, (
        f"Classifier keys mismatch: {set(clfs.keys())} != {expected_names}"
    )


def test_classifiers_fit_predict():
    """Every classifier must fit on X_train and produce valid class labels (0, 1, 2)
    when predicting on X_test."""
    X_train, X_test, y_train, y_test = _iris_split()
    clfs = get_classifiers()
    valid_labels = {0, 1, 2}

    for name, clf in clfs.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        assert len(y_pred) == len(X_test), (
            f"{name}: prediction length {len(y_pred)} != test size {len(X_test)}"
        )
        assert set(y_pred).issubset(valid_labels), (
            f"{name}: predictions contain invalid labels: {set(y_pred) - valid_labels}"
        )


def test_svm_probability():
    """SVC must be instantiated with probability=True so that predict_proba
    is available and returns an (n_samples, 3) array."""
    clfs = get_classifiers()
    svm = clfs["SVM"]

    assert hasattr(svm, "probability"), "SVM must have a 'probability' attribute"
    assert svm.probability is True, "SVM must have probability=True for predict_proba support"

    X_train, X_test, y_train, _ = _iris_split()
    svm.fit(X_train, y_train)
    proba = svm.predict_proba(X_test)

    assert proba.shape == (len(X_test), 3), (
        f"SVM predict_proba shape {proba.shape} != ({len(X_test)}, 3)"
    )
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6,
                               err_msg="SVM probability rows must sum to 1")


def test_xgboost_classifier():
    """XGBClassifier must fit on multiclass data and return predict_proba output
    of shape (n_samples, 3)."""
    clfs = get_classifiers()
    xgb = clfs["XGBoost"]

    X_train, X_test, y_train, _ = _iris_split()
    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)

    assert set(y_pred).issubset({0, 1, 2}), (
        f"XGBoost predictions contain invalid labels: {set(y_pred) - {0, 1, 2}}"
    )

    proba = xgb.predict_proba(X_test)
    assert proba.shape == (len(X_test), 3), (
        f"XGBoost predict_proba shape {proba.shape} != ({len(X_test)}, 3)"
    )
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6,
                               err_msg="XGBoost probability rows must sum to 1")
