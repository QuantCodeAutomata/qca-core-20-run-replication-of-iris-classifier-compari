"""Metrics computation and results formatting for the Iris replication study.

Design note — "specificity" mislabeling
-----------------------------------------
The original paper reports a metric called *Specificity* whose numerical
values match ``sklearn.metrics.balanced_accuracy_score`` rather than the
standard definition of specificity.

True (binary) specificity is the *true-negative rate*:

    specificity = TN / (TN + FP)

``balanced_accuracy_score`` is the arithmetic mean of per-class recall
(sensitivity), i.e. the macro-averaged recall:

    balanced_accuracy = mean(recall_per_class)

These are fundamentally different quantities.  In ``compute_metrics`` we
faithfully compute ``balanced_accuracy_score`` and return it under the key
``'specificity'`` so that the numbers in result tables match the paper.  The
discrepancy is documented here and in the function docstring so that future
readers are not misled.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict:
    """Compute the full set of classification metrics used in the paper.

    Parameters
    ----------
    y_true:
        Ground-truth integer class labels, shape ``(n_samples,)``.
    y_pred:
        Predicted integer class labels, shape ``(n_samples,)``.
    y_proba:
        Predicted class probabilities, shape ``(n_samples, n_classes)``.
        When provided, ROC-AUC is computed with ``multi_class='ovr'`` and
        ``average='weighted'``.  When ``None`` (e.g. estimators that do not
        expose ``predict_proba``), ROC-AUC is set to ``np.nan``.

    Returns
    -------
    dict with keys:

    ``'accuracy'`` : float
        Overall fraction of correctly classified samples, rounded to 3 d.p.
    ``'precision'`` : float
        Weighted-average precision across classes, rounded to 3 d.p.
    ``'recall'`` : float
        Weighted-average recall across classes, rounded to 3 d.p.
    ``'f1'`` : float
        Weighted-average F1 score, rounded to 3 d.p.
    ``'roc_auc'`` : float
        Weighted one-vs-rest ROC-AUC, rounded to 3 d.p., or ``np.nan``.
    ``'confusion_matrix'`` : list[list[int]]
        3×3 confusion matrix as a nested Python list (row = true class,
        column = predicted class).
    ``'specificity'`` : float
        **Mislabeled metric** — see module docstring.  Returns
        ``balanced_accuracy_score(y_true, y_pred)`` rounded to 3 d.p.
        The paper calls this "specificity" but it is actually the
        macro-averaged recall (balanced accuracy).

    Notes
    -----
    All scalar metrics are rounded to 3 decimal places with Python's
    built-in ``round``, which uses banker's rounding (round-half-to-even).
    """
    acc = round(float(accuracy_score(y_true, y_pred)), 3)
    prec = round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 3)
    rec = round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 3)
    f1 = round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 3)
    spec = round(float(balanced_accuracy_score(y_true, y_pred)), 3)
    cm = confusion_matrix(y_true, y_pred).tolist()

    if y_proba is not None:
        auc = round(
            float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")),
            3,
        )
    else:
        auc = float("nan")

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "specificity": spec,
    }


def format_results_table(results_list: list[dict]) -> pd.DataFrame:
    """Convert a list of per-run metric dicts into a formatted summary table.

    Parameters
    ----------
    results_list:
        Each element must contain at minimum the keys ``'branch'``,
        ``'classifier'``, and all metric keys produced by
        :func:`compute_metrics` (``'accuracy'``, ``'precision'``,
        ``'recall'``, ``'f1'``, ``'roc_auc'``, ``'confusion_matrix'``,
        ``'specificity'``).  Additional keys are silently ignored.

    Returns
    -------
    pd.DataFrame
        One row per entry in *results_list*.  Columns:

        ``Branch``, ``Classifier``, ``Accuracy``, ``Precision``, ``Recall``,
        ``F1 Score``, ``ROC-AUC``, ``Specificity``, ``Confusion Matrix``

        The ``Confusion Matrix`` column contains the 3×3 list as-is (a Python
        object column) so it can be inspected without unpacking.

    Notes
    -----
    "Specificity" in the output table carries the same mislabeling caveat
    described in the module docstring: the value is ``balanced_accuracy_score``
    rather than the conventional true-negative-rate definition of specificity.
    """
    rows = []
    for entry in results_list:
        rows.append(
            {
                "Branch": entry["branch"],
                "Classifier": entry["classifier"],
                "Accuracy": entry["accuracy"],
                "Precision": entry["precision"],
                "Recall": entry["recall"],
                "F1 Score": entry["f1"],
                "ROC-AUC": entry["roc_auc"],
                "Specificity": entry["specificity"],
                "Confusion Matrix": entry["confusion_matrix"],
            }
        )
    return pd.DataFrame(rows, columns=[
        "Branch",
        "Classifier",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "Specificity",
        "Confusion Matrix",
    ])
