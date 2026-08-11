"""Experiment 3 — Sensitivity analysis over unresolved paper parameters.

The paper leaves several choices unspecified: random seed, whether the
train/test split is stratified, the number of selected features k (for
branches C and D), and whether preprocessing is fitted before or after the
split (data leakage).  This experiment sweeps a grid over these parameters
to quantify how sensitive the results are to each choice.

Grid (tractable subset)
-----------------------
* seeds           : [0, 1, 2, 3, 4]
* stratify        : [True]              (False rarely used; omitted here)
* k_values        : [1, 2, 3, 4]       (only applies to branches C and D)
* leakage_modes   : [False, True]       (False = paper-faithful leaky)
* branches        : ['A', 'B', 'C', 'D']
* classifiers     : all five from ``get_classifiers``

Total runs ≈ 500 (see ``run_sensitivity_grid`` docstring for exact count).

Usage
-----
    python -m exp.exp_3_sensitivity

Outputs
-------
* ``results/exp3_sensitivity_results.csv``   — full per-run grid results
* ``results/exp3_sensitivity_analysis.csv``  — aggregated analysis table
* ``results/exp3_leakage_impact.png``        — bar chart: leakage impact on accuracy
* ``results/exp3_k_sensitivity.png``         — line chart: accuracy vs k
"""

import itertools
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from loaders.load_data import load_iris_data
from src.classifiers import get_classifiers
from src.experiment import run_single_experiment

RESULTS_DIR: Path = _ROOT / "results"

# Branches that do NOT use feature selection (k is irrelevant)
_NON_FS_BRANCHES: frozenset[str] = frozenset({"A", "B"})
# Branches that DO use feature selection (k is swept)
_FS_BRANCHES: frozenset[str] = frozenset({"C", "D"})


# ---------------------------------------------------------------------------
# 1. Parameter grid configuration
# ---------------------------------------------------------------------------

@dataclass
class SensitivityConfig:
    """Parameter grid for the sensitivity analysis.

    Attributes
    ----------
    seeds:
        List of ``random_state`` values passed to ``train_test_split``.
    stratify_options:
        Whether to stratify the split.  Limited to ``[True]`` for tractability.
    k_values:
        Number of features to keep in branches C and D.  Classic Iris has
        four features, so the valid range is 1–4.
    leakage_modes:
        ``False`` → paper-faithful (preprocessing before split);
        ``True``  → corrected (preprocessing only on training data).
    branches:
        Preprocessing branches to sweep.
    classifiers:
        Names of classifiers (keys from ``get_classifiers``).
    """

    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    stratify_options: list[bool] = field(default_factory=lambda: [True])
    k_values: list[int] = field(default_factory=lambda: [1, 2, 3, 4])
    leakage_modes: list[bool] = field(default_factory=lambda: [False, True])
    branches: list[str] = field(default_factory=lambda: ["A", "B", "C", "D"])
    classifiers: list[str] = field(
        default_factory=lambda: [
            "Decision Tree",
            "Random Forest",
            "SVM",
            "KNN",
            "XGBoost",
        ]
    )


# ---------------------------------------------------------------------------
# 2. Grid runner
# ---------------------------------------------------------------------------

def run_sensitivity_grid(
    X: np.ndarray,
    y: np.ndarray,
    seeds: list[int],
    stratify_options: list[bool],
    k_values: list[int],
    leakage_modes: list[bool],
    branches: list[str],
    classifiers_dict: dict,
) -> pd.DataFrame:
    """Run the full sensitivity grid and return a tidy results DataFrame.

    **Grid size** (with default config):

    * Branches A and B (no feature selection):
      5 seeds × 1 stratify × 2 branches × 5 classifiers × 2 leakage = 100 runs.
    * Branches C and D (feature selection):
      5 seeds × 1 stratify × 2 branches × 5 classifiers × 2 leakage × 4 k = 400 runs.
    * **Total: 500 runs.**

    Parameters
    ----------
    X:
        Full feature matrix.
    y:
        Integer target labels.
    seeds:
        List of random state values to iterate over.
    stratify_options:
        List of booleans controlling train/test stratification.
    k_values:
        Feature-count values to sweep for branches C and D.
    leakage_modes:
        ``[False]`` for leaky (paper-faithful), ``[True]`` for leakage-free,
        or both.
    branches:
        Branch identifiers to include.
    classifiers_dict:
        Dict mapping name → estimator (from ``get_classifiers``).

    Returns
    -------
    pd.DataFrame
        Columns: ``seed``, ``stratify``, ``branch``, ``classifier``, ``k``,
        ``leakage_free``, ``accuracy``, ``f1``, ``balanced_accuracy``,
        ``roc_auc``.
        ``k`` is ``NaN`` for branches A and B.
    """
    non_fs = [b for b in branches if b in _NON_FS_BRANCHES]
    fs = [b for b in branches if b in _FS_BRANCHES]

    # Build a flat list of all (seed, stratify, branch, clf_name, leakage, k) combos
    runs: list[tuple] = []

    for seed, stratify, branch, clf_name, leakage in itertools.product(
        seeds, stratify_options, non_fs, classifiers_dict.keys(), leakage_modes
    ):
        runs.append((seed, stratify, branch, clf_name, leakage, None))

    for seed, stratify, branch, clf_name, leakage, k in itertools.product(
        seeds, stratify_options, fs, classifiers_dict.keys(), leakage_modes, k_values
    ):
        runs.append((seed, stratify, branch, clf_name, leakage, k))

    total = len(runs)
    print(f"  Total combinations: {total}")

    rows: list[dict] = []
    for idx, (seed, stratify, branch, clf_name, leakage, k) in enumerate(runs, 1):
        k_arg: int = k if k is not None else 2  # k unused for A/B
        clf = classifiers_dict[clf_name]
        result = run_single_experiment(
            X=X,
            y=y,
            branch=branch,
            classifier=clf,
            classifier_name=clf_name,
            seed=seed,
            stratify=stratify,
            k=k_arg,
            leakage_free=leakage,
            test_size=0.3,
        )
        rows.append(
            {
                "seed": seed,
                "stratify": stratify,
                "branch": branch,
                "classifier": clf_name,
                "k": k,                         # NaN for A and B
                "leakage_free": leakage,
                "accuracy": result["accuracy"],
                "f1": result["f1"],
                "balanced_accuracy": result["specificity"],  # = balanced_accuracy_score
                "roc_auc": result["roc_auc"],
            }
        )
        if idx % 50 == 0 or idx == total:
            print(f"  [{idx}/{total}] seed={seed} branch={branch} clf={clf_name[:12]} "
                  f"leak={leakage} k={k}  acc={result['accuracy']:.4f}")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Sensitivity analysis
# ---------------------------------------------------------------------------

def analyze_sensitivity(df: pd.DataFrame) -> dict:
    """Summarise the sensitivity of results to each unresolved parameter.

    Parameters
    ----------
    df:
        Output of ``run_sensitivity_grid``.

    Returns
    -------
    dict with keys:

    ``'seed_impact'`` : pd.DataFrame
        Standard deviation of accuracy/f1/balanced_accuracy across seeds,
        grouped by (classifier, branch, k, leakage_free).

    ``'leakage_impact'`` : pd.DataFrame
        Mean accuracy difference (leakage_free=True minus leakage_free=False),
        grouped by (classifier, branch).  Positive → leakage inflated the
        leaky estimate.

    ``'k_impact'`` : pd.DataFrame
        Mean accuracy and F1 by k value for branches C and D, grouped by
        (classifier, branch, k).

    ``'preprocessing_benefit'`` : pd.DataFrame
        Mean accuracy improvement from branch A (raw) to branch B (scaled),
        grouped by classifier, averaged over seeds and leakage modes.

    ``'feature_selection_benefit'`` : pd.DataFrame
        Mean accuracy improvement from branch A (raw) to branch C (selection),
        grouped by (classifier, k), averaged over seeds.
    """
    metrics: list[str] = ["accuracy", "f1", "balanced_accuracy"]

    # ---- seed_impact --------------------------------------------------------
    group_cols = ["classifier", "branch", "k", "leakage_free"]
    seed_impact = (
        df.groupby(group_cols)[metrics]
        .std()
        .reset_index()
        .rename(columns={m: f"{m}_std" for m in metrics})
    )

    # ---- leakage_impact -----------------------------------------------------
    leakage_grp = ["classifier", "branch", "k"]
    leaky = df[~df["leakage_free"]].groupby(leakage_grp)["accuracy"].mean().rename("acc_leaky")
    clean = df[df["leakage_free"]].groupby(leakage_grp)["accuracy"].mean().rename("acc_clean")
    leakage_impact = (
        pd.concat([leaky, clean], axis=1)
        .assign(leakage_inflation=lambda x: x["acc_leaky"] - x["acc_clean"])
        .reset_index()
    )

    # ---- k_impact -----------------------------------------------------------
    k_df = df[df["branch"].isin(_FS_BRANCHES)].dropna(subset=["k"])
    k_impact = (
        k_df.groupby(["classifier", "branch", "k"])[metrics]
        .mean()
        .reset_index()
    )

    # ---- preprocessing_benefit (A → B) ------------------------------------
    branch_a = df[df["branch"] == "A"].groupby("classifier")["accuracy"].mean().rename("acc_A")
    branch_b = df[df["branch"] == "B"].groupby("classifier")["accuracy"].mean().rename("acc_B")
    preprocessing_benefit = (
        pd.concat([branch_a, branch_b], axis=1)
        .assign(benefit=lambda x: x["acc_B"] - x["acc_A"])
        .reset_index()
    )

    # ---- feature_selection_benefit (A → C) ---------------------------------
    branch_a2 = df[df["branch"] == "A"].groupby("classifier")["accuracy"].mean().rename("acc_A")
    branch_c = (
        df[df["branch"] == "C"]
        .groupby(["classifier", "k"])["accuracy"]
        .mean()
        .reset_index()
    )
    # Use the k with highest mean accuracy for each classifier
    best_k_c = branch_c.loc[branch_c.groupby("classifier")["accuracy"].idxmax()].set_index("classifier")
    fs_benefit = pd.concat([branch_a2, best_k_c["accuracy"].rename("acc_C_best")], axis=1)
    fs_benefit = fs_benefit.assign(benefit=lambda x: x["acc_C_best"] - x["acc_A"]).reset_index()

    return {
        "seed_impact": seed_impact,
        "leakage_impact": leakage_impact,
        "k_impact": k_impact,
        "preprocessing_benefit": preprocessing_benefit,
        "feature_selection_benefit": fs_benefit,
    }


# ---------------------------------------------------------------------------
# 4. Plotting helpers
# ---------------------------------------------------------------------------

def _plot_leakage_impact(df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart: mean accuracy by classifier and leakage mode.

    Parameters
    ----------
    df:
        Full grid results DataFrame.
    out_path:
        Output PNG path.
    """
    summary = (
        df.groupby(["classifier", "leakage_free"])["accuracy"]
        .mean()
        .unstack("leakage_free")
        .rename(columns={False: "Leaky (paper)", True: "Leakage-free"})
    )

    classifiers = summary.index.tolist()
    x = np.arange(len(classifiers))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, summary["Leaky (paper)"], width, label="Leaky (paper-faithful)")
    bars2 = ax.bar(x + width / 2, summary["Leakage-free"], width, label="Leakage-free (corrected)")

    ax.set_xlabel("Classifier")
    ax.set_ylabel("Mean Accuracy")
    ax.set_title("Leakage Impact on Accuracy by Classifier\n(averaged over seeds and branches)")
    ax.set_xticks(x)
    ax.set_xticklabels(classifiers, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.bar_label(bars1, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(bars2, fmt="%.3f", padding=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved leakage impact plot to {out_path}")


def _plot_k_sensitivity(df: pd.DataFrame, out_path: Path) -> None:
    """Line chart: mean accuracy vs k by classifier for branches C and D.

    Parameters
    ----------
    df:
        Full grid results DataFrame.
    out_path:
        Output PNG path.
    """
    fs_df = df[df["branch"].isin(_FS_BRANCHES)].dropna(subset=["k"])
    summary = (
        fs_df.groupby(["classifier", "branch", "k"])["accuracy"]
        .mean()
        .reset_index()
    )

    classifiers = sorted(summary["classifier"].unique())
    branches = sorted(summary["branch"].unique())

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    linestyles = {"C": "-", "D": "--"}
    markers = {"C": "o", "D": "s"}

    fig, ax = plt.subplots(figsize=(10, 5))
    color_map = {clf: colors[i % len(colors)] for i, clf in enumerate(classifiers)}

    for clf in classifiers:
        for branch in branches:
            sub = summary[(summary["classifier"] == clf) & (summary["branch"] == branch)]
            if sub.empty:
                continue
            ax.plot(
                sub["k"],
                sub["accuracy"],
                linestyle=linestyles[branch],
                marker=markers[branch],
                color=color_map[clf],
                label=f"{clf} (branch {branch})",
                linewidth=1.5,
                markersize=6,
            )

    ax.set_xlabel("Number of selected features (k)")
    ax.set_ylabel("Mean Accuracy")
    ax.set_title("Accuracy vs k for Feature-Selection Branches\n(branches C and D, averaged over seeds and leakage modes)")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved k-sensitivity plot to {out_path}")


# ---------------------------------------------------------------------------
# 5. Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the sensitivity analysis and save all outputs."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Iris dataset …")
    X, y, feature_names, class_names = load_iris_data()
    print(f"  {X.shape[0]} samples, {X.shape[1]} features")

    classifiers_dict = get_classifiers(random_state=42)

    cfg = SensitivityConfig()
    print(f"\nSensitivity grid configuration:")
    print(f"  seeds           : {cfg.seeds}")
    print(f"  stratify_options: {cfg.stratify_options}")
    print(f"  k_values        : {cfg.k_values}")
    print(f"  leakage_modes   : {cfg.leakage_modes}")
    print(f"  branches        : {cfg.branches}")
    print(f"  classifiers     : {cfg.classifiers}")

    print("\nRunning sensitivity grid …")
    grid_df = run_sensitivity_grid(
        X=X,
        y=y,
        seeds=cfg.seeds,
        stratify_options=cfg.stratify_options,
        k_values=cfg.k_values,
        leakage_modes=cfg.leakage_modes,
        branches=cfg.branches,
        classifiers_dict=classifiers_dict,
    )

    out_results = RESULTS_DIR / "exp3_sensitivity_results.csv"
    grid_df.to_csv(out_results, index=False)
    print(f"\nFull grid saved to {out_results}  ({len(grid_df)} rows)")

    print("\nAnalysing sensitivity …")
    analysis = analyze_sensitivity(grid_df)

    # Flatten analysis into a single CSV for easy inspection
    analysis_rows: list[dict] = []
    for analysis_key, sub_df in analysis.items():
        tagged = sub_df.copy()
        tagged.insert(0, "analysis", analysis_key)
        analysis_rows.append(tagged)
    analysis_df = pd.concat(analysis_rows, ignore_index=True)

    out_analysis = RESULTS_DIR / "exp3_sensitivity_analysis.csv"
    analysis_df.to_csv(out_analysis, index=False)
    print(f"Analysis saved to {out_analysis}")

    # Print key findings
    print("\n--- Seed impact (mean std of accuracy across runs) ---")
    si = analysis["seed_impact"]
    print(si.groupby("classifier")["accuracy_std"].mean().round(4).to_string())

    print("\n--- Leakage inflation (leaky - clean accuracy, mean over branches) ---")
    li = analysis["leakage_impact"]
    print(li.groupby("classifier")["leakage_inflation"].mean().round(4).to_string())

    print("\n--- Preprocessing benefit (branch B - branch A accuracy, by classifier) ---")
    pb = analysis["preprocessing_benefit"]
    print(pb[["classifier", "acc_A", "acc_B", "benefit"]].round(4).to_string(index=False))

    print("\n--- Feature selection benefit (best branch C - branch A, by classifier) ---")
    fsb = analysis["feature_selection_benefit"]
    print(fsb[["classifier", "acc_A", "acc_C_best", "benefit"]].round(4).to_string(index=False))

    # Plots
    print("\nGenerating plots …")
    _plot_leakage_impact(grid_df, RESULTS_DIR / "exp3_leakage_impact.png")
    _plot_k_sensitivity(grid_df, RESULTS_DIR / "exp3_k_sensitivity.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
