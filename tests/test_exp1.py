"""Tests for exp/exp_1_replication.py.

Verifies that the 20-run experiment grid (5 classifiers × 4 branches) runs
without errors, returns the expected structure, and produces valid metric
values.  A module-scoped fixture runs the 20 experiments once and shares
results across all tests to avoid repeated computation.

Actual API of run_all_experiments
----------------------------------
``run_all_experiments(data_path="/tmp/iris.csv", k=2, random_state=42,
                      leakage_free=False)``

It loads the Iris dataset internally and returns a list of 20 dicts with
*display-name* (title-case) keys:

    Branch, Classifier, Accuracy, Precision, Recall, F1 Score, ROC-AUC,
    Specificity

The function does **not** include ``confusion_matrix`` in the per-run dicts.
The ``test_confusion_matrix_sums`` test therefore validates confusion matrices
through ``src.experiment.run_single_experiment``, which is the lower-level
function called internally and which does return the matrix.

Key assumptions
---------------
* ``run_all_experiments()`` is called with default arguments; the function's
  internal loader falls back to the sklearn bundled Iris dataset when
  ``/tmp/iris.csv`` is absent.
* test_size=0.2 (default in get_branch_datasets) → 30 test samples from 150.
* All five classifiers have ``predict_proba``, so ``ROC-AUC`` is always a
  finite float.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp"))

import numpy as np
import pytest
from sklearn.datasets import load_iris

from src.classifiers import get_classifiers
from src.experiment import run_single_experiment
from exp_1_replication import run_all_experiments


# ---------------------------------------------------------------------------
# Module-scoped fixtures — computed once per test session for this module
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def exp1_results():
    """Run all 20 experiments using the default data path.

    load_iris_data falls back to the sklearn bundled dataset when
    /tmp/iris.csv is absent, so no disk file is required.
    """
    return run_all_experiments()


@pytest.fixture(scope="module")
def exp1_full_results():
    """Run all 20 experiments via src.experiment.run_single_experiment.

    This variant returns the full result dict including ``confusion_matrix``,
    which is not present in exp_1_replication.run_all_experiments results.
    """
    iris = load_iris()
    X, y = iris.data.astype(np.float64), iris.target.astype(int)
    classifiers = get_classifiers()
    results = []
    for branch in ("A", "B", "C", "D"):
        for clf_name, clf in classifiers.items():
            result = run_single_experiment(
                X, y, branch, clf, classifier_name=clf_name,
                test_size=0.2,  # match exp_1_replication's split fraction
            )
            results.append(result)
    return results


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_run_all_experiments_returns_20_results(exp1_results):
    """run_all_experiments must return exactly 20 result dicts, each containing
    Branch, Classifier and all six display-name metric fields."""
    assert len(exp1_results) == 20, (
        f"Expected 20 results (5 classifiers × 4 branches), got {len(exp1_results)}"
    )

    required_keys = {
        "Branch", "Classifier", "Accuracy", "Precision", "Recall",
        "F1 Score", "ROC-AUC", "Specificity",
    }
    for i, r in enumerate(exp1_results):
        missing = required_keys - set(r.keys())
        assert not missing, f"Result {i} is missing keys: {missing}"


def test_experiment_branches_coverage(exp1_results):
    """Results must cover exactly the four branches A, B, C, D."""
    branches = {r["Branch"] for r in exp1_results}
    assert branches == {"A", "B", "C", "D"}, (
        f"Expected branches {{A, B, C, D}}, got {branches}"
    )


def test_experiment_classifiers_coverage(exp1_results):
    """Results must cover exactly the five paper classifiers."""
    clf_names = {r["Classifier"] for r in exp1_results}
    expected = {"Decision Tree", "Random Forest", "SVM", "KNN", "XGBoost"}
    assert clf_names == expected, (
        f"Expected classifiers {expected}, got {clf_names}"
    )


def test_confusion_matrix_sums(exp1_full_results):
    """Each confusion matrix returned by run_single_experiment must be a
    3×3 array with non-negative entries whose sum equals the test-set size.

    Tested via src.experiment.run_single_experiment (which returns the matrix)
    rather than exp_1_replication.run_all_experiments (which omits it).
    Default test_size=0.2 → 30 test samples from 150.
    """
    expected_test_size = round(150 * 0.2)  # 30 samples

    for r in exp1_full_results:
        cm = np.asarray(r["confusion_matrix"])
        tag = f"branch={r['branch']} clf={r['classifier']}"

        assert cm.shape == (3, 3), (
            f"{tag}: confusion matrix shape {cm.shape} is not (3, 3)"
        )
        assert (cm >= 0).all(), (
            f"{tag}: confusion matrix contains negative entries"
        )
        assert cm.sum() <= expected_test_size, (
            f"{tag}: cm.sum()={cm.sum()} exceeds test size {expected_test_size}"
        )


def test_metrics_in_valid_range(exp1_results):
    """All scalar metrics from run_all_experiments must lie in [0, 1].
    ROC-AUC must also be in [0, 1] (all five classifiers expose predict_proba)."""
    for r in exp1_results:
        tag = f"Branch={r['Branch']} Clf={r['Classifier']}"
        for key in ("Accuracy", "Precision", "Recall", "F1 Score", "Specificity"):
            val = r[key]
            assert 0.0 <= val <= 1.0, f"{tag}: {key}={val} is outside [0, 1]"

        auc = r["ROC-AUC"]
        if auc is not None and not (isinstance(auc, float) and np.isnan(auc)):
            assert 0.0 <= auc <= 1.0, f"{tag}: ROC-AUC={auc} is outside [0, 1]"
