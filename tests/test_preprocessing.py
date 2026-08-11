"""Tests for src/preprocessing.py.

Exercises ``get_branch_datasets`` across all four branches (A–D) in both
leakage-free and paper-faithful modes.  All data is generated synthetically
in-memory; no files are read from disk.

Key assumptions
---------------
* Branch A:   raw split — no transformation applied.
* Branch B:   mean imputation then MinMax scaling to [0, 1].
* Branch C:   SelectKBest (mutual_info_classif) keeps exactly k features.
* Branch D:   imputation → MinMax scaling → SelectKBest (k features, [0,1]).
* leakage_free=False: transformers are fit on the *full* dataset before the
  split (paper-faithful); all returned values lie in [0, 1] for branches B/D.
* leakage_free=True: transformers are fit on the *training* set only; X_test
  may have values slightly outside [0, 1] for branches B/D.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src.preprocessing import get_branch_datasets


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_data(n_per_class: int = 5, n_features: int = 4, seed: int = 42):
    """Return (X, y) with n_per_class*3 samples in range [0, 10].

    Values intentionally outside [0, 1] so that MinMax scaling is detectable.
    """
    rng = np.random.default_rng(seed)
    n = n_per_class * 3
    X = rng.uniform(0.5, 10.0, size=(n, n_features))
    y = np.repeat([0, 1, 2], n_per_class)
    return X, y


def _make_iris_like(seed: int = 0):
    """Return (X, y) with 150 samples and 4 features, balanced classes."""
    from sklearn.datasets import load_iris
    iris = load_iris()
    return iris.data.copy(), iris.target.copy()


# ---------------------------------------------------------------------------
# Branch A — no transformation
# ---------------------------------------------------------------------------

def test_branch_a_no_transformation():
    """Branch A must not alter feature values; the combined splits recreate X."""
    X, y = _make_data(n_per_class=5)

    X_train, X_test, y_train, y_test = get_branch_datasets(
        X, y, "A", test_size=0.2, stratify=False, random_state=42
    )

    assert len(X_train) + len(X_test) == len(X)

    # Values should be raw (>> 1), confirming no scaling occurred
    assert X_train.max() > 1.0, "Branch A must not scale features"
    assert X_test.max() > 1.0, "Branch A must not scale features"

    # Verify the combined arrays contain exactly the same rows as X
    combined = np.sort(np.vstack([X_train, X_test]), axis=0)
    original = np.sort(X, axis=0)
    np.testing.assert_array_almost_equal(combined, original)


# ---------------------------------------------------------------------------
# Branch B — MinMax scaling
# ---------------------------------------------------------------------------

def test_branch_b_scaling():
    """Branch B with leakage_free=False must scale all features to [0, 1].

    Because the MinMaxScaler is fit on the *full* dataset before the split,
    every value in both X_train and X_test lies exactly in [0, 1].
    """
    X, y = _make_data(n_per_class=5)

    X_train, X_test, y_train, y_test = get_branch_datasets(
        X, y, "B", test_size=0.2, stratify=False, random_state=42, leakage_free=False
    )

    assert X_test.min() >= 0.0 - 1e-9, "MinMax-scaled X_test must have min >= 0"
    assert X_test.max() <= 1.0 + 1e-9, "MinMax-scaled X_test must have max <= 1"
    assert X_train.min() >= 0.0 - 1e-9
    assert X_train.max() <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# Branch C — feature selection only
# ---------------------------------------------------------------------------

def test_branch_c_feature_selection():
    """Branch C with k=2 must reduce 4-feature data to exactly 2 features."""
    X, y = _make_data(n_per_class=10, n_features=4)

    X_train, X_test, y_train, y_test = get_branch_datasets(
        X, y, "C", k=2, test_size=0.2, stratify=False, random_state=42
    )

    assert X_train.shape[1] == 2, (
        f"Branch C with k=2 should produce 2 features, got {X_train.shape[1]}"
    )
    assert X_test.shape[1] == 2


# ---------------------------------------------------------------------------
# Branch D — preprocessing then feature selection
# ---------------------------------------------------------------------------

def test_branch_d_preprocessing_and_selection():
    """Branch D with leakage_free=False must return k features in [0, 1].

    Imputation → MinMax scaling → SelectKBest: values remain in [0, 1]
    because feature selection only picks columns from the already-scaled matrix.
    """
    X, y = _make_data(n_per_class=10, n_features=4)

    X_train, X_test, y_train, y_test = get_branch_datasets(
        X, y, "D", k=2, test_size=0.2, stratify=False, random_state=42, leakage_free=False
    )

    assert X_train.shape[1] == 2, (
        f"Branch D with k=2 should produce 2 features, got {X_train.shape[1]}"
    )
    assert X_train.min() >= 0.0 - 1e-9, "Branch D output must be in [0, 1]"
    assert X_train.max() <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# Leakage-free mode (Branch B)
# ---------------------------------------------------------------------------

def test_leakage_free_branch_b():
    """leakage_free=True must fit transformers on X_train only.

    X_train is guaranteed to be in [0, 1] (the scaler was fit on it).
    X_test may have values slightly outside [0, 1] if the test set contains
    values outside the training min/max — this is the intended behaviour.
    The function must complete without raising an exception.
    """
    X, y = _make_data(n_per_class=10, n_features=4)

    # Must run without error
    X_train, X_test, y_train, y_test = get_branch_datasets(
        X, y, "B", test_size=0.2, stratify=False, random_state=42, leakage_free=True
    )

    # X_train is fit by the scaler, so values are exactly [0, 1]
    assert X_train.min() >= 0.0 - 1e-9
    assert X_train.max() <= 1.0 + 1e-9

    # X_test shape must match the feature count and sample count
    assert X_test.shape[1] == X_train.shape[1]
    assert len(X_train) + len(X_test) == len(X)


# ---------------------------------------------------------------------------
# Split sizes
# ---------------------------------------------------------------------------

def test_split_sizes():
    """With n=150 and test_size=0.2, expect exactly 30 test samples.

    With stratify=True on three balanced classes (50 each), every class
    contributes exactly 10 samples to the test set (50 × 0.2 = 10).
    """
    X, y = _make_iris_like()
    assert len(X) == 150
    assert len(np.unique(y)) == 3

    X_train, X_test, y_train, y_test = get_branch_datasets(
        X, y, "A", test_size=0.2, stratify=True, random_state=42
    )

    assert len(X_test) == 30, f"Expected 30 test samples, got {len(X_test)}"
    assert len(X_train) + len(X_test) == 150

    # Each class should be represented exactly equally in the test set
    unique, counts = np.unique(y_test, return_counts=True)
    assert len(unique) == 3, "All three classes must appear in the test set"
    np.testing.assert_array_equal(
        counts, [10, 10, 10],
        err_msg="Stratified split should give 10 samples per class in test set",
    )
