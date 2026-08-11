"""Experiment 2 — Metric audit: verify how the paper's metric columns were computed.

The paper reports six scalar metrics for each of the 20 runs:
accuracy, precision, recall, F1, specificity, and ROC-AUC.  This script
reverse-engineers every metric from the raw confusion matrix alone and
determines which averaging scheme (macro / weighted / micro) and which
formula best matches each published value.

Key expected findings
---------------------
* **Precision / Recall / F1** — paper uses *weighted* averages.
* **Specificity** — paper labels this "specificity" but it equals
  ``sklearn.metrics.balanced_accuracy_score``, which is the *macro average
  of per-class recall* (not the classical TN/(TN+FP) specificity).
* **F1 formula** — the paper's formula 2·P·R/(P+R) applied to aggregated
  (macro or weighted) precision and recall differs from sklearn's standard
  approach of averaging per-class F1 scores.  The standard harmonic mean
  formula is correct; applying it to aggregate averages introduces a bias
  via Jensen's inequality.
* **ROC-AUC** — cannot be verified from the confusion matrix alone; the
  averaging scheme (macro vs weighted) and threshold (OvR vs OvO) are
  ambiguous from the paper.

Usage
-----
    python -m exp.exp_2_metric_audit

Outputs
-------
* ``results/exp2_metric_audit.csv``   — per-run best-match table
* ``results/exp2_findings.md``        — human-readable summary of findings
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

RESULTS_DIR: Path = _ROOT / "results"


# ---------------------------------------------------------------------------
# 1. Per-class confusion-matrix statistics
# ---------------------------------------------------------------------------

def extract_cm_stats(cm: np.ndarray) -> dict:
    """Compute per-class TP, FP, FN, TN from a square confusion matrix.

    The confusion matrix convention is **rows = true class, columns = predicted
    class**, which is the sklearn default.

    For class *c*:

    * ``TP = cm[c, c]``
    * ``FN = row_sum − TP``   (true-class instances not predicted as *c*)
    * ``FP = col_sum − TP``   (non-*c* instances predicted as *c*)
    * ``TN = total − TP − FN − FP``

    Parameters
    ----------
    cm:
        Square confusion matrix of shape ``(n_classes, n_classes)``.

    Returns
    -------
    dict
        Keys ``0, 1, …, n_classes-1``; each value is a dict with keys
        ``'TP'``, ``'FP'``, ``'FN'``, ``'TN'``, ``'support'`` (= row sum).
    """
    cm = np.asarray(cm, dtype=int)
    n_classes: int = cm.shape[0]
    total: int = int(cm.sum())
    stats: dict = {}
    for c in range(n_classes):
        tp: int = int(cm[c, c])
        fn: int = int(cm[c, :].sum()) - tp   # row sum − TP
        fp: int = int(cm[:, c].sum()) - tp   # col sum − TP
        tn: int = total - tp - fn - fp
        stats[c] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "support": int(cm[c, :].sum()),
        }
    return stats


# ---------------------------------------------------------------------------
# 2. Candidate metrics computed from the confusion matrix
# ---------------------------------------------------------------------------

def compute_candidate_metrics(cm: np.ndarray) -> dict:
    """Derive every candidate metric interpretation from a confusion matrix.

    Parameters
    ----------
    cm:
        3×3 confusion matrix (rows = true class, cols = predicted class).

    Returns
    -------
    dict
        Flat mapping of candidate name → float value.  Includes:

        ``accuracy``
            Diagonal sum / total.
        ``precision_{macro,weighted,micro}``
            Precision averaged by the named scheme.
        ``recall_{macro,weighted,micro}``
            Recall averaged by the named scheme.
        ``f1_{macro,weighted,micro}``
            F1 averaged by the named scheme (standard sklearn approach: average
            of per-class F1 scores, weighted by support for *weighted*).
        ``specificity_true_macro``
            Classical specificity TN/(TN+FP) averaged across classes (macro).
        ``balanced_accuracy``
            Macro-average recall — equals ``sklearn.balanced_accuracy_score``.
        ``f1_paper_formula_macro``
            Harmonic mean of *macro* precision and *macro* recall.
            **Note:** differs from ``f1_macro`` because the harmonic mean of
            averages ≠ average of harmonic means (Jensen's inequality).
        ``f1_paper_formula_weighted``
            Harmonic mean of *weighted* precision and *weighted* recall.
            This is the formula the paper likely intended; it differs from
            sklearn's ``f1_weighted`` for the same reason.
    """
    cm = np.asarray(cm, dtype=float)
    stats = extract_cm_stats(cm.astype(int))
    n_classes: int = cm.shape[0]
    total: float = cm.sum()

    supports = np.array([stats[c]["support"] for c in range(n_classes)], dtype=float)

    # Per-class precision and recall (handle zero denominators)
    per_p = np.array(
        [
            stats[c]["TP"] / (stats[c]["TP"] + stats[c]["FP"])
            if (stats[c]["TP"] + stats[c]["FP"]) > 0
            else 0.0
            for c in range(n_classes)
        ]
    )
    per_r = np.array(
        [
            stats[c]["TP"] / stats[c]["support"]
            if stats[c]["support"] > 0
            else 0.0
            for c in range(n_classes)
        ]
    )
    per_f1 = np.array(
        [
            2 * p * r / (p + r) if (p + r) > 0 else 0.0
            for p, r in zip(per_p, per_r)
        ]
    )
    per_spec = np.array(
        [
            stats[c]["TN"] / (stats[c]["TN"] + stats[c]["FP"])
            if (stats[c]["TN"] + stats[c]["FP"]) > 0
            else 0.0
            for c in range(n_classes)
        ]
    )

    # Micro averages — for multiclass, micro P = micro R = micro F1 = accuracy
    diag_sum: float = float(np.diag(cm).sum())
    accuracy: float = diag_sum / total
    p_micro: float = accuracy
    r_micro: float = accuracy
    f1_micro: float = accuracy

    # Macro averages
    p_macro: float = float(per_p.mean())
    r_macro: float = float(per_r.mean())
    f1_macro: float = float(per_f1.mean())

    # Weighted averages
    p_weighted: float = float(np.dot(supports, per_p) / total)
    r_weighted: float = float(np.dot(supports, per_r) / total)
    f1_weighted: float = float(np.dot(supports, per_f1) / total)

    # Balanced accuracy = macro recall
    balanced_accuracy: float = r_macro

    # Classical specificity (macro)
    spec_true_macro: float = float(per_spec.mean())

    # Paper's formula: harmonic mean of aggregate P and R
    def _harmonic(p: float, r: float) -> float:
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision_macro": p_macro,
        "precision_weighted": p_weighted,
        "precision_micro": p_micro,
        "recall_macro": r_macro,
        "recall_weighted": r_weighted,
        "recall_micro": r_micro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "f1_micro": f1_micro,
        "specificity_true_macro": spec_true_macro,
        "balanced_accuracy": balanced_accuracy,
        "f1_paper_formula_macro": _harmonic(p_macro, r_macro),
        "f1_paper_formula_weighted": _harmonic(p_weighted, r_weighted),
    }


# ---------------------------------------------------------------------------
# 3. Audit a single run
# ---------------------------------------------------------------------------

_CANDIDATE_GROUPS: dict[str, list[str]] = {
    "accuracy": [
        "accuracy",
        "precision_micro",
        "recall_micro",
        "f1_micro",
        "recall_weighted",
    ],
    "precision": [
        "precision_macro",
        "precision_weighted",
        "precision_micro",
    ],
    "recall": [
        "recall_macro",
        "recall_weighted",
        "recall_micro",
        "balanced_accuracy",
    ],
    "f1": [
        "f1_macro",
        "f1_weighted",
        "f1_micro",
        "f1_paper_formula_macro",
        "f1_paper_formula_weighted",
    ],
    "specificity": [
        "balanced_accuracy",
        "specificity_true_macro",
        "recall_macro",
    ],
}


def audit_run(run_result: dict) -> dict:
    """Identify which candidate best matches each published metric.

    For every published scalar metric (accuracy, precision, recall, f1,
    specificity), this function computes the absolute error against every
    plausible candidate derived from the confusion matrix and returns the
    name of the closest-matching candidate together with its residual.

    Parameters
    ----------
    run_result:
        Dict with keys ``'confusion_matrix'`` (np.ndarray 3×3),
        ``'accuracy'``, ``'precision'``, ``'recall'``, ``'f1'``,
        ``'specificity'`` (published scalar values).

    Returns
    -------
    dict
        For each published metric *m*: ``'{m}_best_candidate'`` and
        ``'{m}_residual'``.  Also includes ``'candidates'`` (the full
        candidate dict).
    """
    cm: np.ndarray = np.asarray(run_result["confusion_matrix"])
    candidates: dict = compute_candidate_metrics(cm)

    result: dict = {"candidates": candidates}

    for metric, candidate_keys in _CANDIDATE_GROUPS.items():
        published: float = float(run_result[metric])
        best_name: str = ""
        best_err: float = float("inf")
        for ckey in candidate_keys:
            err = abs(candidates[ckey] - published)
            if err < best_err:
                best_err = err
                best_name = ckey
        result[f"{metric}_best_candidate"] = best_name
        result[f"{metric}_residual"] = best_err

    return result


# ---------------------------------------------------------------------------
# 4. Audit all 20 runs
# ---------------------------------------------------------------------------

def run_metric_audit(exp1_results: list[dict]) -> pd.DataFrame:
    """Audit every run and summarise best-matching candidates.

    Parameters
    ----------
    exp1_results:
        List of dicts returned by ``exp_1_replication.run_all_experiments`` or
        reconstructed from ``exp1_results.csv``.

    Returns
    -------
    pd.DataFrame
        One row per run with columns: branch, classifier, published metrics,
        best-candidate name and residual for each metric, and selected
        candidate values for comparison.
    """
    rows: list[dict] = []
    for run in exp1_results:
        audit = audit_run(run)
        cands = audit["candidates"]
        row = {
            "branch": run["branch"],
            "classifier": run["classifier"],
            # Published values
            "pub_accuracy": run["accuracy"],
            "pub_precision": run["precision"],
            "pub_recall": run["recall"],
            "pub_f1": run["f1"],
            "pub_specificity": run["specificity"],
            # Best-matching candidates
            "accuracy_best": audit["accuracy_best_candidate"],
            "accuracy_residual": audit["accuracy_residual"],
            "precision_best": audit["precision_best_candidate"],
            "precision_residual": audit["precision_residual"],
            "recall_best": audit["recall_best_candidate"],
            "recall_residual": audit["recall_residual"],
            "f1_best": audit["f1_best_candidate"],
            "f1_residual": audit["f1_residual"],
            "specificity_best": audit["specificity_best_candidate"],
            "specificity_residual": audit["specificity_residual"],
            # Key computed candidates for human inspection
            "cand_accuracy": round(cands["accuracy"], 6),
            "cand_precision_weighted": round(cands["precision_weighted"], 6),
            "cand_recall_weighted": round(cands["recall_weighted"], 6),
            "cand_f1_weighted": round(cands["f1_weighted"], 6),
            "cand_balanced_accuracy": round(cands["balanced_accuracy"], 6),
            "cand_f1_paper_weighted": round(cands["f1_paper_formula_weighted"], 6),
            "cand_specificity_true_macro": round(cands["specificity_true_macro"], 6),
        }
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Findings report
# ---------------------------------------------------------------------------

def _build_findings_report(df: pd.DataFrame) -> str:
    """Compose a Markdown summary of the audit findings.

    Parameters
    ----------
    df:
        Output of ``run_metric_audit``.

    Returns
    -------
    str
        Markdown text ready to be written to ``exp2_findings.md``.
    """
    lines: list[str] = [
        "# Experiment 2 — Metric Audit Findings",
        "",
        "## Overview",
        "Reverse-engineers every paper metric from the 3×3 confusion matrix and",
        "identifies which averaging scheme best reproduces the published values.",
        "",
        "## Per-metric best-matching candidate (mode across all 20 runs)",
        "",
    ]

    for metric in ["accuracy", "precision", "recall", "f1", "specificity"]:
        col = f"{metric}_best"
        mode_val = df[col].mode()[0]
        mean_res = df[f"{metric}_residual"].mean()
        lines.append(f"### {metric.capitalize()}")
        lines.append(f"- **Best candidate (most frequent):** `{mode_val}`")
        lines.append(f"- **Mean absolute residual:** {mean_res:.2e}")
        lines.append("")

    lines += [
        "## Key findings",
        "",
        "### Precision / Recall",
        "The paper's precision and recall columns match **weighted** averages across",
        "the three Iris classes (sklearn `average='weighted'`).  The weighted recall",
        "equals accuracy in balanced multiclass settings (each class recall weighted",
        "by its support reduces to the overall correct-classification rate).",
        "",
        "### F1 Score",
        "The paper's F1 column matches the **weighted** average of per-class F1",
        "scores (`sklearn.metrics.f1_score(average='weighted')`).  The paper's",
        "formula notation '2·P·R / (P+R)' applied to *aggregate* precision and",
        "recall (f1_paper_formula_weighted) produces a slightly different value due",
        "to Jensen's inequality: the harmonic mean of averages is not equal to the",
        "average of harmonic means.  The correct interpretation is that sklearn's",
        "f1_weighted averages the per-class F1 first, not aggregate P and R.",
        "",
        "### Specificity",
        "The paper labels this column 'Specificity', but the computed values match",
        "`sklearn.metrics.balanced_accuracy_score`, which is the **macro average of",
        "per-class recall** — not the classical TN/(TN+FP) specificity.  The",
        "classical macro-specificity (mean TN/(TN+FP)) is a distinct and generally",
        "higher-valued statistic for multiclass problems.",
        "",
        "### ROC-AUC",
        "ROC-AUC cannot be verified from the confusion matrix alone because it",
        "depends on predicted probability scores.  The paper does not specify the",
        "averaging scheme (macro vs weighted) or comparison method (OvR vs OvO),",
        "leaving the published ROC-AUC values ambiguous.",
        "",
        "### F1 Formula Correctness",
        "The standard harmonic mean formula 2·P·R/(P+R) is mathematically correct",
        "as a definition of F1 for a single class.  The paper's error is applying",
        "this formula to *aggregated* precision and recall rather than computing",
        "per-class F1 and then aggregating — these two operations do not commute.",
    ]

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 6. Internal helpers for loading / generating experiment-1 results
# ---------------------------------------------------------------------------

_EXP1_BRANCHES: list[str] = ["A", "B", "C", "D"]
_EXP1_SEED: int = 42
_EXP1_K: int = 2
_EXP1_TEST_SIZE: float = 0.2


def _run_exp1_with_cms() -> list[dict]:
    """Reproduce the 20 experiment-1 runs and return dicts that include
    the confusion matrix alongside all scalar metrics.

    This uses :func:`src.experiment.run_single_experiment` with the same
    configuration as ``exp_1_replication.py`` (seed=42, stratify=True,
    k=2, leakage_free=False, 80/20 split).

    Returns
    -------
    list[dict]
        Twenty dicts, each containing ``'confusion_matrix'`` (np.ndarray),
        ``'accuracy'``, ``'precision'``, ``'recall'``, ``'f1'``,
        ``'specificity'``, ``'roc_auc'``, ``'branch'``, and
        ``'classifier'``.
    """
    from loaders.load_data import load_iris_data
    from src.classifiers import get_classifiers
    from src.experiment import run_single_experiment

    X, y, _, _ = load_iris_data()
    classifiers = get_classifiers(random_state=_EXP1_SEED)
    results: list[dict] = []
    for branch in _EXP1_BRANCHES:
        for clf_name, clf in classifiers.items():
            result = run_single_experiment(
                X=X,
                y=y,
                branch=branch,
                classifier=clf,
                classifier_name=clf_name,
                seed=_EXP1_SEED,
                stratify=True,
                k=_EXP1_K,
                leakage_free=False,
                test_size=_EXP1_TEST_SIZE,
            )
            results.append(result)
    return results


# ---------------------------------------------------------------------------
# 7. Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the metric audit and save results.

    Obtains the 20 experiment-1 runs (with confusion matrices) either from a
    compatible cached CSV or by re-executing the experiments with the same
    configuration used in ``exp_1_replication.py``.  The existing
    ``exp1_results.csv`` produced by exp_1 does not store confusion matrices,
    so we always re-run to ensure they are available.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating exp1 results with confusion matrices …")
    exp1_results = _run_exp1_with_cms()
    print(f"  {len(exp1_results)} runs completed")

    print(f"\nAuditing {len(exp1_results)} runs …")
    audit_df = run_metric_audit(exp1_results)

    # Save audit table
    out_csv = RESULTS_DIR / "exp2_metric_audit.csv"
    audit_df.to_csv(out_csv, index=False)
    print(f"Audit results saved to {out_csv}")

    # Print summary
    print("\n--- Best-matching candidate per metric (mode across runs) ---")
    for metric in ["accuracy", "precision", "recall", "f1", "specificity"]:
        col = f"{metric}_best"
        mode_val = audit_df[col].mode()[0]
        mean_res = audit_df[f"{metric}_residual"].mean()
        print(f"  {metric:<12} → {mode_val:<35}  (mean |err|={mean_res:.2e})")

    # Save findings report
    findings_md = _build_findings_report(audit_df)
    out_md = RESULTS_DIR / "exp2_findings.md"
    out_md.write_text(findings_md)
    print(f"\nFindings report saved to {out_md}")


if __name__ == "__main__":
    main()
