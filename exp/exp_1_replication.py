"""Experiment 1: 20-run replication of the paper's core results.

5 classifiers × 4 data-preparation branches = 20 independent runs.

Branches
--------
A   Raw data — no preprocessing, no feature selection.
B   Preprocessing only (MinMax scaling + mean imputation per preprocessing.py).
C   Feature selection only (SelectKBest, k=2).
D   Preprocessing + feature selection.

Assumptions (paper does not specify these values)
-------------------------------------------------
ASSUMPTION: k=2 for SelectKBest (paper does not specify).
ASSUMPTION: random_state=42 for splits and classifiers (paper does not specify).
ASSUMPTION: Stratified 80/20 train/test split (paper does not specify).
ASSUMPTION: Using classic 150-row Iris dataset (paper implies a 1201-row variant).
ASSUMPTION: 'Specificity' in the paper = balanced_accuracy_score (paper mislabels this metric).
NOTE: Paper implies preprocessing before splitting (leakage-prone); implemented
      faithfully with leakage_free=False as the default.
"""

from __future__ import annotations

import os
import sys

# Ensure project root is on the path so that 'data' and 'src' are importable.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; must be set before pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from loaders.load_data import load_iris_data
from src.classifiers import get_classifiers
from src.metrics import compute_metrics
from src.preprocessing import get_branch_datasets

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BRANCHES: list[str] = ["A", "B", "C", "D"]

BRANCH_LABELS: dict[str, str] = {
    "A": "A: Raw",
    "B": "B: Preprocessing",
    "C": "C: Feature Selection",
    "D": "D: Preprocessing + Feature Selection",
}

# Display-name columns used in the paper's result tables.
METRIC_COLUMNS: list[str] = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
    "Specificity",
]

# Mapping from compute_metrics() internal keys to display names.
_METRIC_KEY_MAP: dict[str, str] = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 Score",
    "roc_auc": "ROC-AUC",
    "specificity": "Specificity",
}

_RESULTS_DIR = os.path.join(_PROJECT_ROOT, "results")

_ASSUMPTIONS_TEXT = """
Assumptions and Notes
=====================
  ASSUMPTION : k=2 for SelectKBest (paper does not specify).
  ASSUMPTION : random_state=42 for splits and classifiers (paper does not specify).
  ASSUMPTION : Stratified 80/20 train/test split (paper does not specify).
  ASSUMPTION : Using classic 150-row Iris dataset (paper implies 1201-row variant).
  ASSUMPTION : 'Specificity' = balanced_accuracy_score (paper mislabels this metric).
  NOTE       : Paper implies preprocessing before splitting (leakage-prone).
               Implemented faithfully with leakage_free=False.
"""


# ---------------------------------------------------------------------------
# Core experiment functions
# ---------------------------------------------------------------------------

def run_single_experiment(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    clf_name: str,
    clf,
) -> dict:
    """Train one classifier and return its evaluation metrics.

    Parameters
    ----------
    X_train, X_test : np.ndarray
        Pre-processed feature arrays for the current branch.
    y_train, y_test : np.ndarray
        Integer class label arrays.
    clf_name : str
        Human-readable classifier name used as the ``'Classifier'`` value in
        the returned dict.
    clf :
        An sklearn-compatible estimator supporting ``fit``, ``predict``, and
        ``predict_proba``.

    Returns
    -------
    dict
        Contains ``'Classifier'`` plus one key per display-name metric:
        ``'Accuracy'``, ``'Precision'``, ``'Recall'``, ``'F1 Score'``,
        ``'ROC-AUC'``, ``'Specificity'``.  The ``'Branch'`` key is **not**
        included here; it is appended by :func:`run_all_experiments`.
    """
    clf.fit(X_train, y_train)
    y_pred: np.ndarray = clf.predict(X_test)
    y_proba: np.ndarray = clf.predict_proba(X_test)

    raw_metrics = compute_metrics(y_test, y_pred, y_proba)

    result: dict = {"Classifier": clf_name}
    for src_key, display_key in _METRIC_KEY_MAP.items():
        result[display_key] = raw_metrics[src_key]
    return result


def run_all_experiments(
    data_path: str = "/tmp/iris.csv",
    k: int = 2,
    random_state: int = 42,
    leakage_free: bool = False,
) -> list[dict]:
    """Run all 20 experiments (5 classifiers × 4 branches) and return results.

    Parameters
    ----------
    data_path : str
        Path to the iris CSV file.  Defaults to ``'/tmp/iris.csv'``.
    k : int
        Number of features for SelectKBest (branches C and D).
        ASSUMPTION: k=2 (paper does not specify).
    random_state : int
        Seed for train/test splits and stochastic classifiers.
        ASSUMPTION: 42 (paper does not specify).
    leakage_free : bool
        ``False`` (default) reproduces the paper's leakage-prone preprocessing
        order (transformers fit before the split).  ``True`` is the
        methodologically correct alternative.

    Returns
    -------
    list[dict]
        Twenty result dicts.  Each dict contains ``'Branch'``, ``'Classifier'``,
        and one key per display-name metric (``'Accuracy'`` through
        ``'Specificity'``).
    """
    X, y, *_ = load_iris_data(data_path)
    classifiers = get_classifiers(random_state=random_state)
    results: list[dict] = []

    for branch in BRANCHES:
        X_train, X_test, y_train, y_test = get_branch_datasets(
            X, y,
            branch=branch,
            k=k,
            random_state=random_state,
            test_size=0.2,
            stratify=True,
            leakage_free=leakage_free,
        )
        for clf_name, clf in classifiers.items():
            result = run_single_experiment(
                X_train, X_test, y_train, y_test, clf_name, clf
            )
            result["Branch"] = branch
            results.append(result)

    return results


def build_results_tables(results: list[dict]) -> dict[str, pd.DataFrame]:
    """Build per-branch result DataFrames (Tables 1–4 from the paper).

    Parameters
    ----------
    results : list[dict]
        Output of :func:`run_all_experiments`.

    Returns
    -------
    dict[str, pd.DataFrame]
        Maps each branch letter (``'A'``–``'D'``) to a DataFrame with columns:
        ``Classifier``, ``Accuracy``, ``Precision``, ``Recall``, ``F1 Score``,
        ``ROC-AUC``, ``Specificity``.
    """
    df = pd.DataFrame(results)
    tables: dict[str, pd.DataFrame] = {}
    for branch in BRANCHES:
        branch_df = (
            df.loc[df["Branch"] == branch, ["Classifier"] + METRIC_COLUMNS]
            .reset_index(drop=True)
        )
        tables[branch] = branch_df
    return tables


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _save_metrics_comparison_plot(results: list[dict], output_path: str) -> None:
    """Save a grouped bar chart comparing classifier performance across branches.

    One sub-plot is drawn per metric.  Within each sub-plot, bars are grouped
    by classifier and coloured by branch.

    Parameters
    ----------
    results : list[dict]
        Output of :func:`run_all_experiments`.
    output_path : str
        Destination file path (PNG).
    """
    df = pd.DataFrame(results)
    classifiers: list[str] = list(df["Classifier"].unique())
    n_branches = len(BRANCHES)
    n_classifiers = len(classifiers)

    bar_width = 0.18
    branch_colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    x = np.arange(n_classifiers)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        "Classifier Performance Across Branches (Exp. 1 — Paper Replication)",
        fontsize=13,
        fontweight="bold",
    )
    axes_flat = axes.flatten()

    for ax_idx, metric in enumerate(METRIC_COLUMNS):
        ax = axes_flat[ax_idx]
        for b_idx, branch in enumerate(BRANCHES):
            branch_df = df[df["Branch"] == branch]
            values = [
                branch_df.loc[branch_df["Classifier"] == clf, metric].iloc[0]
                for clf in classifiers
            ]
            offset = (b_idx - (n_branches - 1) / 2) * bar_width
            ax.bar(
                x + offset,
                values,
                width=bar_width,
                label=BRANCH_LABELS[branch],
                color=branch_colors[b_idx],
                edgecolor="white",
                linewidth=0.4,
            )

        ax.set_title(metric, fontweight="bold", fontsize=11)
        ax.set_ylabel("Score")
        ax.set_xticks(x)
        ax.set_xticklabels(classifiers, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(axis="y", alpha=0.3, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all 20 experiments, print tables, save CSVs, and save the plot."""
    print(_ASSUMPTIONS_TEXT)

    print("Running 20 experiments (5 classifiers x 4 branches) ...")
    results = run_all_experiments(
        data_path="/tmp/iris.csv", k=2, random_state=42, leakage_free=False
    )
    tables = build_results_tables(results)

    os.makedirs(_RESULTS_DIR, exist_ok=True)

    # --- Print and save per-branch tables ---
    for branch in BRANCHES:
        table_num = ord(branch) - ord("A") + 1
        print(f"\n{'=' * 72}")
        print(f"Table {table_num}: Branch {BRANCH_LABELS[branch]}")
        print("=" * 72)
        display = tables[branch].copy()
        for col in METRIC_COLUMNS:
            display[col] = display[col].map(lambda v: f"{v:.4f}")
        print(display.to_string(index=False))

        csv_path = os.path.join(_RESULTS_DIR, f"exp1_table_{branch}.csv")
        tables[branch].to_csv(csv_path, index=False)
        print(f"  -> saved {csv_path}")

    # --- Save combined results CSV ---
    all_results_path = os.path.join(_RESULTS_DIR, "exp1_results.csv")
    pd.DataFrame(results).to_csv(all_results_path, index=False)
    print(f"\nFull results saved to {all_results_path}")

    # --- Save metrics comparison plot ---
    plot_path = os.path.join(_RESULTS_DIR, "exp1_metrics_comparison.png")
    _save_metrics_comparison_plot(results, plot_path)
    print(f"Metrics comparison plot saved to {plot_path}")


if __name__ == "__main__":
    main()
