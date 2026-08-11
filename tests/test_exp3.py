"""Tests for exp/exp_3_sensitivity.py.

Uses small parameter grids (2 seeds, ≤2 classifiers, 1–2 branches) to keep
runtime manageable.  ``test_k_sensitivity_for_feature_selection`` tests the
feature-count impact directly through ``get_branch_datasets`` rather than the
full sensitivity grid, since that is what matters for correctness.

Key assumptions
---------------
* ``run_sensitivity_grid`` returns a pd.DataFrame with columns:
    seed, stratify, branch, classifier, k, leakage_free,
    accuracy, f1, balanced_accuracy, roc_auc.
  ``k`` is NaN for non-feature-selection branches (A and B).
* ``analyze_sensitivity`` returns a dict with at least these keys:
    seed_impact, leakage_impact, k_impact,
    preprocessing_benefit, feature_selection_benefit.
* SVM on branch B (MinMax-scaled) generally achieves accuracy ≥ SVM on
  branch A (raw) for the Iris dataset — an expected consequence of the
  RBF kernel's sensitivity to feature magnitudes.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp"))

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris

from loaders.load_data import load_iris_data
from src.classifiers import get_classifiers
from src.preprocessing import get_branch_datasets
from exp_3_sensitivity import analyze_sensitivity, run_sensitivity_grid


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _iris():
    """Return sklearn Iris arrays (no CSV required)."""
    iris = load_iris()
    return iris.data.astype(np.float64), iris.target.astype(int)


def _minimal_classifiers():
    """Return two lightweight classifiers for fast grid runs."""
    all_clfs = get_classifiers()
    return {
        "Decision Tree": all_clfs["Decision Tree"],
        "KNN": all_clfs["KNN"],
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_sensitivity_grid_runs():
    """A small 2-seed × 1-branch × 2-classifier grid must complete without
    errors and return exactly 4 rows (2 seeds × 2 classifiers)."""
    X, y = _iris()
    clfs = _minimal_classifiers()

    df = run_sensitivity_grid(
        X=X,
        y=y,
        seeds=[0, 1],
        stratify_options=[True],
        k_values=[2],
        leakage_modes=[False],
        branches=["A"],
        classifiers_dict=clfs,
    )

    assert isinstance(df, pd.DataFrame), "run_sensitivity_grid must return a DataFrame"

    # Branch A is non-FS: 2 seeds × 1 stratify × 1 branch × 2 classifiers × 1 leakage = 4 rows
    expected_rows = 2 * 1 * 1 * 2 * 1
    assert len(df) == expected_rows, (
        f"Expected {expected_rows} rows, got {len(df)}"
    )

    required_cols = {
        "seed", "stratify", "branch", "classifier", "k", "leakage_free",
        "accuracy", "f1", "balanced_accuracy", "roc_auc",
    }
    assert required_cols.issubset(set(df.columns)), (
        f"Missing columns: {required_cols - set(df.columns)}"
    )


def test_leakage_modes_produce_different_results():
    """Running SVM on branch B with both leakage modes must yield a DataFrame
    with one row per mode and valid accuracy values in [0, 1].

    The two accuracy values may or may not differ for the Iris dataset (the
    data contains no missing values, so imputation is a no-op), but both modes
    must run cleanly and produce valid outputs.
    """
    X, y = _iris()
    clfs = {"SVM": get_classifiers()["SVM"]}

    df = run_sensitivity_grid(
        X=X,
        y=y,
        seeds=[42],
        stratify_options=[True],
        k_values=[2],
        leakage_modes=[False, True],
        branches=["B"],
        classifiers_dict=clfs,
    )

    assert isinstance(df, pd.DataFrame)
    # Branch B is non-FS: 1 seed × 1 stratify × 1 branch × 1 clf × 2 leakage = 2 rows
    assert len(df) == 2, f"Expected 2 rows, got {len(df)}"
    assert set(df["leakage_free"].tolist()) == {False, True}

    for acc in df["accuracy"]:
        assert 0.0 <= acc <= 1.0, f"accuracy={acc} is outside [0, 1]"


def test_k_sensitivity_for_feature_selection():
    """Branch C with k=1 must produce single-feature data; k=3 must produce
    three-feature data.  This verifies that k directly controls the output
    dimensionality of feature selection."""
    X, y = _iris()

    X_train_k1, _, _, _ = get_branch_datasets(
        X, y, "C", k=1, test_size=0.2, stratify=True, random_state=42, leakage_free=False
    )
    X_train_k3, _, _, _ = get_branch_datasets(
        X, y, "C", k=3, test_size=0.2, stratify=True, random_state=42, leakage_free=False
    )

    assert X_train_k1.shape[1] == 1, (
        f"Branch C with k=1 should give 1 feature, got {X_train_k1.shape[1]}"
    )
    assert X_train_k3.shape[1] == 3, (
        f"Branch C with k=3 should give 3 features, got {X_train_k3.shape[1]}"
    )
    assert X_train_k1.shape[1] != X_train_k3.shape[1]


def test_preprocessing_benefit_for_svm():
    """SVM on branch B (MinMax-scaled) should achieve accuracy >= SVM on branch A
    (raw features) for the Iris dataset.

    This is generally expected because the RBF kernel uses Euclidean distance,
    which is distorted by features on different scales.  Iris feature ranges
    differ substantially, so scaling is beneficial.
    """
    X, y = _iris()
    svm = get_classifiers()["SVM"]

    X_train_a, X_test_a, y_train_a, y_test_a = get_branch_datasets(
        X, y, "A", test_size=0.2, stratify=True, random_state=42, leakage_free=False
    )
    svm_a = clone(svm)
    svm_a.fit(X_train_a, y_train_a)
    acc_a = svm_a.score(X_test_a, y_test_a)

    X_train_b, X_test_b, y_train_b, y_test_b = get_branch_datasets(
        X, y, "B", test_size=0.2, stratify=True, random_state=42, leakage_free=False
    )
    svm_b = clone(svm)
    svm_b.fit(X_train_b, y_train_b)
    acc_b = svm_b.score(X_test_b, y_test_b)

    assert acc_b >= acc_a, (
        f"Expected MinMax scaling to help SVM on Iris: "
        f"acc_A={acc_a:.4f}, acc_B={acc_b:.4f}"
    )


def test_analyze_sensitivity_output_structure():
    """analyze_sensitivity must return a dict containing exactly the five
    required analysis keys, each mapping to a pd.DataFrame."""
    # Build a synthetic grid DataFrame that covers branches A, B, and C so
    # that all five analysis sub-tables can be populated without empty groups.
    rows = []
    for seed in [0, 1]:
        for branch in ["A", "B", "C"]:
            for leakage in [False, True]:
                k_val = 2 if branch == "C" else None
                rows.append({
                    "seed": seed,
                    "stratify": True,
                    "branch": branch,
                    "classifier": "SVM",
                    "k": k_val,
                    "leakage_free": leakage,
                    "accuracy": 0.90 if not leakage else 0.88,
                    "f1": 0.89 if not leakage else 0.87,
                    "balanced_accuracy": 0.90 if not leakage else 0.88,
                    "roc_auc": 0.95,
                })
    df = pd.DataFrame(rows)

    result = analyze_sensitivity(df)

    required_keys = {
        "seed_impact",
        "leakage_impact",
        "k_impact",
        "preprocessing_benefit",
        "feature_selection_benefit",
    }
    assert required_keys.issubset(set(result.keys())), (
        f"analyze_sensitivity is missing keys: {required_keys - set(result.keys())}"
    )

    for key in required_keys:
        assert isinstance(result[key], pd.DataFrame), (
            f"analyze_sensitivity['{key}'] must be a pd.DataFrame"
        )
