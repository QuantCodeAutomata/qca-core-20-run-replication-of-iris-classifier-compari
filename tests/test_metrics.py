"""Tests for src/metrics.py.

Covers compute_metrics and format_results_table.  All test data is generated
in-memory using NumPy; no disk I/O is required.

Key assumptions
---------------
* ``compute_metrics`` rounds all scalar outputs to 3 decimal places.
* ``specificity`` is actually ``balanced_accuracy_score`` — the paper mislabels it.
* ``roc_auc`` is ``np.nan`` when ``y_proba`` is not supplied.
* ``confusion_matrix`` is returned as a nested Python list (not ndarray).
* ``format_results_table`` uses title-cased column names with spaces
  (e.g., ``'F1 Score'``, ``'ROC-AUC'``).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score

from src.metrics import compute_metrics, format_results_table


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_labels(n_per_class: int = 10, seed: int = 0):
    """Return (y_true, y_pred) for 3-class, n_per_class*3 sample problem."""
    rng = np.random.default_rng(seed)
    y_true = np.repeat([0, 1, 2], n_per_class)
    y_pred = rng.choice([0, 1, 2], size=len(y_true))
    return y_true, y_pred


def _make_proba(n: int, seed: int = 1) -> np.ndarray:
    """Return a valid (n, 3) probability matrix with rows summing to 1."""
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(3), size=n)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_compute_metrics_basic():
    """All scalar metrics lie in [0, 1] and are rounded to 3 decimal places;
    the confusion matrix entries sum to the number of samples."""
    y_true, y_pred = _make_labels(n_per_class=10, seed=42)
    n = len(y_true)

    m = compute_metrics(y_true, y_pred)

    assert 0.0 <= m["accuracy"] <= 1.0
    assert 0.0 <= m["precision"] <= 1.0
    assert 0.0 <= m["recall"] <= 1.0
    assert 0.0 <= m["f1"] <= 1.0
    assert 0.0 <= m["specificity"] <= 1.0

    # confusion_matrix is a nested list; its total must equal n
    cm_sum = sum(sum(row) for row in m["confusion_matrix"])
    assert cm_sum == n

    # All scalar metrics must be exactly equal to their 3-decimal rounded value
    for key in ("accuracy", "precision", "recall", "f1", "specificity"):
        assert round(m[key], 3) == m[key], (
            f"{key}={m[key]} is not rounded to 3 decimal places"
        )


def test_compute_metrics_perfect():
    """Perfect predictions must yield accuracy=precision=recall=f1=1.0."""
    y = np.array([0, 0, 1, 1, 2, 2])
    m = compute_metrics(y, y)

    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0


def test_compute_metrics_with_proba():
    """When y_proba is supplied, roc_auc is a finite float in [0, 1]."""
    y_true, y_pred = _make_labels(n_per_class=10, seed=3)
    y_proba = _make_proba(len(y_true), seed=3)

    m = compute_metrics(y_true, y_pred, y_proba)

    assert not np.isnan(m["roc_auc"]), "roc_auc should not be NaN when y_proba is supplied"
    assert 0.0 <= m["roc_auc"] <= 1.0


def test_balanced_accuracy_as_specificity():
    """The 'specificity' field must match sklearn.metrics.balanced_accuracy_score.

    This is the key finding: the paper mislabels balanced accuracy as
    specificity.  The two are fundamentally different quantities, but the
    compute_metrics function faithfully reproduces the paper's numbers by
    returning balanced_accuracy_score under the 'specificity' key.
    """
    y_true, y_pred = _make_labels(n_per_class=10, seed=7)

    m = compute_metrics(y_true, y_pred)

    expected = round(balanced_accuracy_score(y_true, y_pred), 3)
    assert m["specificity"] == expected, (
        f"specificity={m['specificity']} but balanced_accuracy_score={expected}"
    )


def test_confusion_matrix_structure():
    """The confusion matrix must be a 3×3 structure with non-negative integers."""
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])  # perfect

    m = compute_metrics(y_true, y_pred)
    cm = np.array(m["confusion_matrix"])

    assert cm.shape == (3, 3), f"Expected 3×3 confusion matrix, got {cm.shape}"
    assert (cm >= 0).all(), "Confusion matrix entries must be non-negative"
    assert np.issubdtype(cm.dtype, np.integer), (
        "Confusion matrix entries should be integer dtype"
    )


def test_format_results_table():
    """format_results_table converts a list of result dicts to a DataFrame with
    the expected (title-cased) column names and one row per result dict."""
    results = [
        {
            "branch": "A",
            "classifier": "SVM",
            "accuracy": 0.9,
            "precision": 0.9,
            "recall": 0.9,
            "f1": 0.9,
            "roc_auc": 0.95,
            "specificity": 0.9,
            "confusion_matrix": [[5, 0, 0], [0, 5, 0], [0, 0, 5]],
        },
        {
            "branch": "B",
            "classifier": "KNN",
            "accuracy": 0.8,
            "precision": 0.8,
            "recall": 0.8,
            "f1": 0.8,
            "roc_auc": 0.85,
            "specificity": 0.8,
            "confusion_matrix": [[4, 1, 0], [0, 5, 0], [0, 0, 5]],
        },
    ]
    df = format_results_table(results)

    assert isinstance(df, pd.DataFrame), "format_results_table must return a DataFrame"
    assert len(df) == 2, f"Expected 2 rows, got {len(df)}"

    expected_cols = [
        "Branch",
        "Classifier",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "Specificity",
        "Confusion Matrix",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Column '{col}' missing from format_results_table output"
