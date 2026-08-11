"""Tests for exp/exp_2_metric_audit.py.

Verifies that confusion-matrix-based metric reconstruction matches sklearn
ground truth, and demonstrates the F1 formula error documented in the paper.

Key assumptions
---------------
* ``extract_cm_stats(cm)`` accepts a single confusion matrix and returns a
  dict keyed by class index (0, 1, 2), each with keys TP, FP, FN, TN, support.
* ``compute_candidate_metrics(cm)`` accepts only a confusion matrix and returns
  a flat dict of candidate metric values including:
    accuracy, precision_weighted, recall_weighted, f1_weighted, balanced_accuracy,
    f1_paper_formula_weighted.
* The ``f1_paper_formula_weighted`` key stores the *incorrect* formula from the
  paper: 2·P_weighted·R_weighted / (P_weighted + R_weighted).  This is the
  harmonic mean of *aggregate* precision and recall, which differs from
  sklearn's approach of averaging *per-class* harmonic means.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp"))

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from exp_2_metric_audit import compute_candidate_metrics, extract_cm_stats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cm_to_labels(cm: np.ndarray):
    """Reconstruct y_true and y_pred arrays from a confusion matrix.

    Needed to compare CM-derived metrics against sklearn functions.
    Convention: cm[true_class, pred_class].
    """
    y_true, y_pred = [], []
    n_classes = cm.shape[0]
    for true_c in range(n_classes):
        for pred_c in range(n_classes):
            count = int(cm[true_c, pred_c])
            y_true.extend([true_c] * count)
            y_pred.extend([pred_c] * count)
    return np.array(y_true), np.array(y_pred)


# Confusion matrix with imperfect predictions: precision ≠ recall per class,
# so standard F1 ≠ paper's formula.
_CM_IMPERFECT = np.array([
    [8, 2, 0],
    [0, 9, 1],
    [0, 0, 10],
], dtype=int)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_extract_cm_stats_basic():
    """For a perfect 3×3 confusion matrix, each class must have TP = support,
    FP = 0, FN = 0, and TN = total - support."""
    cm = np.array([[10, 0, 0], [0, 10, 0], [0, 0, 10]], dtype=int)
    total = 30

    stats = extract_cm_stats(cm)

    for cls in range(3):
        class_count = 10  # each class has 10 samples
        assert stats[cls]["TP"] == class_count, (
            f"class {cls}: TP={stats[cls]['TP']} != {class_count}"
        )
        assert stats[cls]["FP"] == 0, f"class {cls}: FP should be 0 for perfect CM"
        assert stats[cls]["FN"] == 0, f"class {cls}: FN should be 0 for perfect CM"
        assert stats[cls]["TN"] == total - class_count, (
            f"class {cls}: TN={stats[cls]['TN']} != {total - class_count}"
        )


def test_compute_candidate_metrics_accuracy():
    """accuracy derived from the confusion matrix must match sklearn.accuracy_score."""
    cm = _CM_IMPERFECT
    y_true, y_pred = _cm_to_labels(cm)

    metrics = compute_candidate_metrics(cm)
    sklearn_acc = accuracy_score(y_true, y_pred)

    assert abs(metrics["accuracy"] - sklearn_acc) < 1e-10, (
        f"CM accuracy={metrics['accuracy']:.6f} != sklearn={sklearn_acc:.6f}"
    )


def test_compute_candidate_metrics_balanced_acc():
    """balanced_accuracy from the CM must match sklearn.balanced_accuracy_score.

    This is the metric mislabeled as 'specificity' in the paper.
    """
    cm = _CM_IMPERFECT
    y_true, y_pred = _cm_to_labels(cm)

    metrics = compute_candidate_metrics(cm)
    sklearn_bal = balanced_accuracy_score(y_true, y_pred)

    assert abs(metrics["balanced_accuracy"] - sklearn_bal) < 1e-10, (
        f"CM balanced_accuracy={metrics['balanced_accuracy']:.6f} != "
        f"sklearn={sklearn_bal:.6f}"
    )


def test_f1_formula_correctness():
    """Demonstrates the paper's F1 formula error.

    The standard weighted F1 (average of per-class harmonic means, weighted by
    support) must match sklearn's f1_score(average='weighted').

    The paper's formula — harmonic mean of the *aggregate* weighted precision
    and recall — produces a different value due to Jensen's inequality: the
    harmonic mean does not commute with the weighted average.  This test
    verifies both claims on an imperfect confusion matrix where per-class
    precision ≠ recall.
    """
    cm = _CM_IMPERFECT
    y_true, y_pred = _cm_to_labels(cm)

    metrics = compute_candidate_metrics(cm)
    sklearn_f1 = f1_score(y_true, y_pred, average="weighted")

    # Standard formula must match sklearn exactly (within floating-point tolerance)
    assert abs(metrics["f1_weighted"] - sklearn_f1) < 1e-10, (
        f"Standard f1_weighted={metrics['f1_weighted']:.8f} should match "
        f"sklearn f1={sklearn_f1:.8f}"
    )

    # Paper's formula must differ from sklearn (demonstrating the error)
    paper_f1 = metrics["f1_paper_formula_weighted"]
    assert abs(paper_f1 - sklearn_f1) > 1e-6, (
        f"Paper formula f1={paper_f1:.8f} should differ from sklearn f1={sklearn_f1:.8f}. "
        "If they are equal the confusion matrix needs non-equal per-class P and R."
    )


def test_weighted_averages_match_sklearn():
    """Support-weighted precision and recall derived from the CM must match
    sklearn.metrics.precision_score and recall_score with average='weighted'."""
    cm = _CM_IMPERFECT
    y_true, y_pred = _cm_to_labels(cm)

    metrics = compute_candidate_metrics(cm)
    sklearn_prec = precision_score(y_true, y_pred, average="weighted")
    sklearn_rec = recall_score(y_true, y_pred, average="weighted")

    assert abs(metrics["precision_weighted"] - sklearn_prec) < 1e-10, (
        f"precision_weighted={metrics['precision_weighted']:.8f} != "
        f"sklearn={sklearn_prec:.8f}"
    )
    assert abs(metrics["recall_weighted"] - sklearn_rec) < 1e-10, (
        f"recall_weighted={metrics['recall_weighted']:.8f} != "
        f"sklearn={sklearn_rec:.8f}"
    )
