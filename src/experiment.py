"""Core experiment runner shared across all exp_* scripts.

``run_single_experiment`` is the single entry-point for training and evaluating
one (branch, classifier, seed, …) combination.  It returns a plain dict so that
results are easy to serialise and aggregate.
"""

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.preprocessing import get_branch_datasets


def run_single_experiment(
    X: np.ndarray,
    y: np.ndarray,
    branch: str,
    classifier,
    classifier_name: str | None = None,
    seed: int = 42,
    stratify: bool = True,
    k: int = 2,
    leakage_free: bool = False,
    test_size: float = 0.3,
) -> dict:
    """Train and evaluate one classifier on one branch configuration.

    Parameters
    ----------
    X:
        Full feature matrix, shape ``(n_samples, n_features)``.
    y:
        Integer class labels, shape ``(n_samples,)``.
    branch:
        Preprocessing branch — one of ``'A'``, ``'B'``, ``'C'``, ``'D'``.
    classifier:
        An unfitted sklearn-compatible estimator.  The function calls
        ``sklearn.base.clone`` internally so the original object is never
        mutated.
    classifier_name:
        Human-readable name stored in the result dict.  Defaults to the
        class name of the estimator when ``None``.
    seed:
        Random seed forwarded to ``train_test_split`` inside ``get_branch_datasets``.
    stratify:
        Whether to preserve the class distribution across the split.
    k:
        Number of features to keep for branches C and D.
    leakage_free:
        If ``False`` (default, paper-faithful) preprocessing is applied to the
        entire dataset before the split.  If ``True`` preprocessors are fit
        only on training data.
    test_size:
        Fraction of data reserved for testing.

    Returns
    -------
    dict with keys:
        ``branch``, ``classifier``, ``seed``, ``stratify``, ``k``,
        ``leakage_free``, ``accuracy``, ``precision``, ``recall``, ``f1``,
        ``specificity``, ``roc_auc``, ``confusion_matrix``.
    """
    clf = clone(classifier)
    clf_name: str = classifier_name if classifier_name is not None else type(clf).__name__

    X_train, X_test, y_train, y_test = get_branch_datasets(
        X, y, branch,
        k=k,
        random_state=seed,
        test_size=test_size,
        stratify=stratify,
        leakage_free=leakage_free,
    )

    clf.fit(X_train, y_train)
    y_pred: np.ndarray = clf.predict(X_test)

    y_prob: np.ndarray | None = None
    if hasattr(clf, "predict_proba"):
        y_prob = clf.predict_proba(X_test)

    cm: np.ndarray = confusion_matrix(y_test, y_pred)
    accuracy: float = accuracy_score(y_test, y_pred)
    precision: float = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall: float = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1: float = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    specificity: float = balanced_accuracy_score(y_test, y_pred)

    roc_auc: float | None = None
    if y_prob is not None:
        try:
            roc_auc = roc_auc_score(
                y_test, y_prob, multi_class="ovr", average="weighted"
            )
        except ValueError:
            roc_auc = None

    return {
        "branch": branch,
        "classifier": clf_name,
        "seed": seed,
        "stratify": stratify,
        "k": k,
        "leakage_free": leakage_free,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
    }
