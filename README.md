# Iris Classifier Comparison — 20-Run Replication Study

A faithful replication and methodological audit of a paper comparing five machine-learning classifiers across four data-processing configurations on the Iris dataset.

## Project Structure

```
repo/
├── loaders/            # Dataset loading utilities
│   └── load_data.py
├── src/                # Core implementations
│   ├── classifiers.py  # Five classifier definitions
│   ├── metrics.py      # Metric computation (with documented mislabeling fix)
│   ├── preprocessing.py# Four branch preprocessing pipelines
│   └── experiment.py   # Single-run experiment runner
├── exp/                # Experiment scripts
│   ├── exp_1_replication.py   # Core 20-run replication
│   ├── exp_2_metric_audit.py  # Metric definition audit
│   └── exp_3_sensitivity.py   # Sensitivity analysis
├── tests/              # pytest tests (31 tests, all passing)
├── results/            # Output artifacts and RESULTS.md
│   └── RESULTS.md      # Summary of all findings
└── README.md
```

## Experiments

### Exp 1: Core 20-Run Replication

Reproduces the paper's main comparison table: **5 classifiers × 4 data branches = 20 runs**.

| Branch | Description |
|--------|-------------|
| A | Raw dataset (no transformation) |
| B | Preprocessing only (mean imputation + MinMax scaling) |
| C | Feature selection only (SelectKBest, mutual information, k=2) |
| D | Preprocessing + feature selection |

**Classifiers**: Decision Tree, Random Forest, SVM, KNN, XGBoost

**Metrics**: Accuracy, Precision (weighted), Recall (weighted), F1 (weighted), ROC-AUC (weighted OvR), Confusion Matrix, Specificity\*

\* Paper's "Specificity" is `balanced_accuracy_score`; see Exp 2.

### Exp 2: Metric Audit

Reverse-engineers the paper's metric columns from confusion matrices to identify formula and labeling errors.

**Key findings**:
- Precision/Recall/F1 → weighted multiclass averages
- Paper's F1 formula is incorrect (Jensen's inequality); standard harmonic mean required
- "Specificity" → `balanced_accuracy_score` (macro recall), not TN/(TN+FP)
- ROC-AUC remains ambiguous (no confusion-matrix recovery possible)

### Exp 3: Sensitivity Analysis

Quantifies how much results vary over unresolved paper parameters:
- Random seed (5 seeds tested)
- Stratification strategy
- Leakage-prone vs leakage-free preprocessing order
- SelectKBest k ∈ {1, 2, 3, 4}

**Key finding**: Seed variance (σ ≈ 0.02) dominates leakage inflation (+0.003–0.009),
making the random seed the most impactful omitted parameter.

## Setup

```bash
pip install numpy pandas scikit-learn xgboost matplotlib
```

The dataset is loaded from `/tmp/iris.csv`. Place the Iris CSV file there before running.
If the file is absent, the code automatically falls back to sklearn's built-in Iris dataset.

## Running Experiments

```bash
# Core 20-run replication
python exp/exp_1_replication.py

# Metric audit
python exp/exp_2_metric_audit.py

# Sensitivity analysis
python exp/exp_3_sensitivity.py
```

## Running Tests

```bash
pytest tests/ -v
```

Expected output: **31 passed**

## Documented Assumptions

Because the paper omits critical reproducibility details, the following assumptions are used:

| Parameter | Value | Paper |
|-----------|-------|-------|
| Dataset size | 150 rows | ~1201 rows implied |
| Train/test split | 80/20 stratified | Not specified |
| Random seed | 42 | Not specified |
| SelectKBest k | 2 | Not specified |
| Transformation order | Before split (paper-faithful) | Implied by Figure 1 |
| ROC-AUC convention | weighted OvR | Not specified |

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for full metric tables and findings.

## Notes on Replication Fidelity

- The paper implies a 1201-row Iris variant; only the classic 150-row dataset is publicly available.
- The paper's Figure 1 suggests transformations are applied before the train/test split (data leakage). `exp_1_replication.py` faithfully reproduces this. `exp_3_sensitivity.py` compares leakage-prone vs leakage-free results.
- The paper's "Specificity" values are `balanced_accuracy_score` (confirmed by Exp 2 audit).
- The paper's printed F1 formula contains a typographical error; the standard harmonic mean is used throughout.
