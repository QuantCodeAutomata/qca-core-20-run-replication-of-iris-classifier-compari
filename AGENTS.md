# AGENTS.md — Persistent Project Memory

## Project Overview
Replication study of a paper comparing 5 classifiers across 4 data configurations on the Iris dataset.

## Dataset
- File: iris.csv (downloaded to /tmp/iris.csv, never committed to git)
- 150 rows, 4 numeric features, 3 balanced classes (50 each)
- Classes: Iris-setosa, Iris-versicolor, Iris-virginica
- Features: sepal length, sepal width, petal length, petal width
- No missing values
- Paper appears to use a 1201-row variant; our implementation uses the classic 150-row dataset (best-effort reconstruction)

## Data Path Convention
- Dataset must be loaded from /tmp/iris.csv (outside the repo)
- data/load_data.py handles loading with fallback to sklearn's built-in dataset

## Experiment Structure
- exp_1: 5 classifiers × 4 branches = 20 runs (main replication)
- exp_2: Metric audit from confusion matrices
- exp_3: Sensitivity analysis over unresolved parameters

## Key Methodology Notes
- Paper implies preprocessing BEFORE train/test split (leakage-prone, but paper-faithful for exp_1)
- Branches: A=raw, B=preprocessing only, C=feature selection only, D=preprocessing+feature selection
- Classifiers: Decision Tree, Random Forest, SVM, KNN, XGBoost
- Metrics: accuracy, precision (weighted), recall (weighted), F1 (weighted), ROC-AUC, confusion matrix, "specificity" (=balanced_accuracy_score)
- F1 formula in paper is WRONG; use standard harmonic mean
- "Specificity" in paper is mislabeled balanced accuracy

## Implemented Module Contracts (as of core data/src implementation)

### data/load_data.py — `load_iris_data(data_path='/tmp/iris.csv')`
- Returns `(X: float64 ndarray, y: int ndarray, feature_names: list, class_names: list)`
- Encodes classes: Iris-setosa=0, Iris-versicolor=1, Iris-virginica=2
- FileNotFoundError triggers sklearn fallback (feature names differ: sklearn appends "(cm)")
- `_CLASS_NAMES` / `_CLASS_MAP` module-level constants ensure consistent label ordering

### src/classifiers.py — `get_classifiers(random_state=42)`
- Returns dict with exactly 5 keys: Decision Tree, Random Forest, SVM, KNN, XGBoost
- `SVC(probability=True)` is mandatory for `predict_proba` / ROC-AUC
- XGBoost: `use_label_encoder=False` retained for paper fidelity; silently ignored in xgboost≥2.0
- KNN has no random_state (deterministic k-NN)

### src/metrics.py — `compute_metrics(y_true, y_pred, y_proba=None)`
- All scalar results rounded to 3 decimal places via Python built-in `round`
- `roc_auc_score` uses `multi_class='ovr', average='weighted'`; returns `float('nan')` if y_proba is None
- `confusion_matrix` returned as nested Python list (not ndarray)
- `specificity` key holds `balanced_accuracy_score`, NOT true TNR — documented mislabeling

### src/metrics.py — `format_results_table(results_list)`
- Input list of dicts must have keys: branch, classifier, + all compute_metrics keys
- Output columns: Branch, Classifier, Accuracy, Precision, Recall, F1 Score, ROC-AUC, Specificity, Confusion Matrix

### src/preprocessing.py — `get_branch_datasets(X, y, branch, k=2, ...)`
- Branch A: raw split only; Branches B/C/D use sklearn Pipeline internally
- Branch B: `SimpleImputer(strategy='mean')` → `MinMaxScaler()` (NOT StandardScaler)
- Branch C: `SelectKBest(mutual_info_classif, k=k)` (NOT f_classif)
- `leakage_free=False` (default): fit transformers on full X, then split (paper-faithful)
- `leakage_free=True`: split first, Pipeline.fit_transform on X_train only (correct)
- `mutual_info_classif` has internal randomness; no random_state exposed via SelectKBest

### src/experiment.py — `run_single_experiment(X, y, branch, classifier, ...)`
- Delegates preprocessing to `get_branch_datasets` from `src.preprocessing`
- Signature: `(X, y, branch, classifier, classifier_name=None, seed=42, stratify=True, k=2, leakage_free=False, test_size=0.2)`
- Returns dict with lowercase keys: `branch, classifier, seed, stratify, k, leakage_free, accuracy, precision, recall, f1, specificity, roc_auc, confusion_matrix`
- `confusion_matrix` is a numpy ndarray (not a list)
- `specificity` = `balanced_accuracy_score` (paper mislabeling convention)
- Uses `sklearn.base.clone` internally — original estimator is never mutated

### exp/exp_1_replication.py — implemented interface
- `run_single_experiment(X_train, X_test, y_train, y_test, clf_name, clf) -> dict`
  - Returns `{'Classifier': str, 'Accuracy': float, ...}` with CAPITALIZED display keys
  - Branch key NOT included; appended by `run_all_experiments`
- `run_all_experiments(data_path='/tmp/iris.csv', k=2, random_state=42, leakage_free=False) -> list[dict]`
  - Returns list of 20 dicts; each includes `'Branch'` + capitalized metric display keys
  - IMPORTANT: Does NOT include `confusion_matrix` in result dicts or CSV output
- `main()` saves to: `exp1_results.csv` (NO confusion_matrix column), `exp1_table_{A,B,C,D}.csv`, `exp1_metrics_comparison.png`
- `exp1_results.csv` columns: `Classifier, Accuracy, Precision, Recall, F1 Score, ROC-AUC, Specificity, Branch`

### exp/exp_2_metric_audit.py — IMPLEMENTED
- `extract_cm_stats(cm: np.ndarray) -> dict` — per-class TP/FP/FN/TN from 3×3 CM
- `compute_candidate_metrics(cm: np.ndarray) -> dict` — all averaging schemes from CM
- `audit_run(run_result: dict) -> dict` — finds best-matching candidate per metric
- `run_metric_audit(exp1_results: list[dict]) -> pd.DataFrame` — audits 20 runs
- `main()` — always re-runs 20 experiments (via `src.experiment.run_single_experiment`) to get confusion matrices since `exp1_results.csv` lacks them
- Key findings (balanced Iris dataset):
  - accuracy → `accuracy` (exact)
  - precision → `precision_weighted` (exact)
  - recall → `recall_macro` (= `recall_weighted` = accuracy on balanced data)
  - f1 → `f1_macro` (≈ `f1_weighted` on balanced data, residual ≈ 1e-17)
  - specificity → `balanced_accuracy` (exact; confirms paper mislabeling)
- Outputs: `exp2_metric_audit.csv`, `exp2_findings.md`

### exp/exp_3_sensitivity.py — IMPLEMENTED
- `SensitivityConfig` dataclass: seeds=[0..4], stratify=[True], k_values=[1,2,3,4], leakage_modes=[False,True], branches=['A','B','C','D'], 5 classifiers
- `run_sensitivity_grid(X, y, seeds, stratify_options, k_values, leakage_modes, branches, classifiers_dict) -> pd.DataFrame`
  - 500 total runs: 100 (A/B, no k sweep) + 400 (C/D, k swept over 4 values)
  - Branches A/B: k column is NaN (irrelevant); branches C/D: k is swept
  - Uses `test_size=0.3` (different from exp_1's 0.2 — intentional for sensitivity sweep)
  - Output columns: seed, stratify, branch, classifier, k, leakage_free, accuracy, f1, balanced_accuracy, roc_auc
- `analyze_sensitivity(df) -> dict` with keys: seed_impact, leakage_impact, k_impact, preprocessing_benefit, feature_selection_benefit
- Outputs: `exp3_sensitivity_results.csv`, `exp3_sensitivity_analysis.csv`, `exp3_leakage_impact.png`, `exp3_k_sensitivity.png`
- Key findings: leakage inflates accuracy ~0.002–0.007 across classifiers; feature selection / preprocessing provide marginal benefit on classic Iris; seed variance std ~0.02

## CRITICAL: exp_1 vs exp_2/3 split configurations
- exp_1 uses `test_size=0.2` (80/20 split)
- exp_3 uses `test_size=0.3` (70/30 split) — deliberate, for sensitivity sweep
- exp_2's `_run_exp1_with_cms()` uses `test_size=0.2` to match exp_1

## Library Choices (Context7 verified)
- sklearn: all classification metrics, preprocessing, feature selection — confirmed
- xgboost: XGBClassifier — confirmed
- pandas/numpy: data manipulation — standard
- itertools.product: used in exp_3 for grid construction

## Test Suite (31 tests, all passing — `python -m pytest tests/ -v`)

### conftest.py (project root)
- Inserts project root and `exp/` onto `sys.path` at collection time
- Enables both `from src.X import Y` and `from exp_1_replication import Z`

### tests/test_metrics.py (6 tests)
- `test_compute_metrics_basic` — scalars in [0,1], rounded to 3dp, cm sums to n
- `test_compute_metrics_perfect` — perfect preds → all metrics 1.0
- `test_compute_metrics_with_proba` — roc_auc finite when y_proba supplied
- `test_balanced_accuracy_as_specificity` — specificity == balanced_accuracy_score
- `test_confusion_matrix_structure` — 3×3, non-negative integers
- `test_format_results_table` — returns DataFrame with correct column names

### tests/test_preprocessing.py (6 tests)
- `test_branch_a_no_transformation` — combined splits reconstruct original X
- `test_branch_b_scaling` — leakage_free=False: all values in [0, 1]
- `test_branch_c_feature_selection` — k=2 → 2-column output
- `test_branch_d_preprocessing_and_selection` — k=2, values in [0,1]
- `test_leakage_free_branch_b` — X_train in [0,1], runs without error
- `test_split_sizes` — n=150, test_size=0.2, stratify=True → 30 test, 10/class

### tests/test_classifiers.py (4 tests)
- `test_get_classifiers_returns_all` — exactly 5 keys matching paper names
- `test_classifiers_fit_predict` — all fit/predict with valid class labels {0,1,2}
- `test_svm_probability` — probability=True, predict_proba shape (n, 3)
- `test_xgboost_classifier` — fit/predict valid, predict_proba shape (n, 3)

### tests/test_exp1.py (5 tests + 2 module-scoped fixtures)
- `exp1_results` fixture: calls `run_all_experiments()` (no args, loads data internally)
- `exp1_full_results` fixture: calls `src.experiment.run_single_experiment` to get CMs
- `test_run_all_experiments_returns_20_results` — 20 dicts with capitalized keys
- `test_experiment_branches_coverage` — {A,B,C,D} exact coverage
- `test_experiment_classifiers_coverage` — 5 classifier names exact coverage
- `test_confusion_matrix_sums` — via `exp1_full_results`: 3×3, non-negative, sum ≤ 30
- `test_metrics_in_valid_range` — Accuracy/Precision/Recall/F1 Score/Specificity in [0,1]
- NOTE: `run_all_experiments` returns CAPITALIZED keys (Branch, Classifier, Accuracy, …)
  and OMITS confusion_matrix. CM tests use `src.experiment.run_single_experiment`.

### tests/test_exp2.py (5 tests)
- Uses `_CM_IMPERFECT = [[8,2,0],[0,9,1],[0,0,10]]` as reference confusion matrix
- `test_extract_cm_stats_basic` — perfect CM: TP=support, FP=FN=0, TN=total-support
- `test_compute_candidate_metrics_accuracy` — matches sklearn.accuracy_score
- `test_compute_candidate_metrics_balanced_acc` — matches sklearn.balanced_accuracy_score
- `test_f1_formula_correctness` — f1_weighted matches sklearn; f1_paper_formula_weighted differs
- `test_weighted_averages_match_sklearn` — precision/recall_weighted match sklearn

### tests/test_exp3.py (5 tests)
- `test_sensitivity_grid_runs` — 2 seeds × 1 branch × 2 classifiers = 4 rows
- `test_leakage_modes_produce_different_results` — SVM/branch B, both modes, 2 rows
- `test_k_sensitivity_for_feature_selection` — branch C: k=1 → 1 col, k=3 → 3 cols
- `test_preprocessing_benefit_for_svm` — acc_B ≥ acc_A for SVM on Iris
- `test_analyze_sensitivity_output_structure` — all 5 keys, all pd.DataFrame

## CRITICAL API details discovered during testing

### exp_1_replication.run_all_experiments
- Signature: `(data_path='/tmp/iris.csv', k=2, random_state=42, leakage_free=False)`
- Does NOT take X, y, or classifiers as arguments — loads internally
- Returns dicts with DISPLAY-NAME (capitalized) keys: Branch, Classifier, Accuracy,
  Precision, Recall, F1 Score, ROC-AUC, Specificity
- OMITS confusion_matrix from every result dict

### src/experiment.run_single_experiment (the lower-level function)
- Signature: `(X, y, branch, classifier, classifier_name=None, seed=42, stratify=True, k=2, leakage_free=False, test_size=0.2)`
- Default test_size=0.2 (NOT 0.3 as the old apply_branch_* code had)
- Returns lowercase keys including confusion_matrix (numpy ndarray)
- Originally imported from broken `apply_branch_leaky/leakage_free` — FIXED to use `get_branch_datasets`

### exp_2_metric_audit.extract_cm_stats
- Signature: `extract_cm_stats(cm)` — single argument, NO class_idx
- Returns dict keyed by class index (0, 1, 2), each value has TP, FP, FN, TN, support

### exp_2_metric_audit.compute_candidate_metrics
- Signature: `compute_candidate_metrics(cm)` — single argument, NO y_true/y_pred
- Key fields: accuracy, precision_weighted, recall_weighted, f1_weighted,
  balanced_accuracy, f1_paper_formula_weighted, f1_paper_formula_macro

## File Locations
- /workspace/project/data/load_data.py — dataset loading
- /workspace/project/src/classifiers.py — classifier definitions
- /workspace/project/src/metrics.py — metric computation (with format_results_table)
- /workspace/project/src/preprocessing.py — preprocessing pipelines (get_branch_datasets)
- /workspace/project/src/experiment.py — shared experiment runner (run_single_experiment)
- /workspace/project/exp/exp_1_replication.py — main 20-run replication (IMPLEMENTED)
- /workspace/project/exp/exp_2_metric_audit.py — metric audit (IMPLEMENTED)
- /workspace/project/exp/exp_3_sensitivity.py — sensitivity analysis (IMPLEMENTED)
- /workspace/project/conftest.py — pytest path setup (sys.path for src/ and exp/)
- /workspace/project/tests/__init__.py — empty
- /workspace/project/tests/test_metrics.py — 6 tests
- /workspace/project/tests/test_preprocessing.py — 6 tests
- /workspace/project/tests/test_classifiers.py — 4 tests
- /workspace/project/tests/test_exp1.py — 5 tests
- /workspace/project/tests/test_exp2.py — 5 tests
- /workspace/project/tests/test_exp3.py — 5 tests
- /workspace/project/results/ — output metrics and plots
