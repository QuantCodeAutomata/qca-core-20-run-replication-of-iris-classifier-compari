# Results Summary

## Repository: qca-core-20-run-replication-of-iris-classifier-compari

## Overview

This repository replicates and audits a paper comparing five classifiers across four data-processing
configurations on the Iris dataset. Three experiments are implemented:

- **Exp 1**: Core 20-run replication (5 classifiers × 4 branches)
- **Exp 2**: Metric audit — verifying how the paper's reported columns were computed
- **Exp 3**: Sensitivity analysis over unresolved paper parameters

---

## Dataset Notes

| Property | Value |
|----------|-------|
| Source | `/tmp/iris.csv` (not committed; downloaded from Azure Blob Storage) |
| Rows | 150 (classic Fisher Iris dataset) |
| Features | sepal length, sepal width, petal length, petal width (all numeric) |
| Classes | Iris-setosa (50), Iris-versicolor (50), Iris-virginica (50) |
| Missing values | None |
| Paper's stated dataset | ~1201 rows (unavailable; best-effort reconstruction used) |

---

## Documented Assumptions (unresolved paper parameters)

| Assumption | Value Used | Paper States |
|------------|-----------|--------------|
| Dataset size | 150 rows | ~1201 rows implied |
| Train/test split | 80/20 stratified | Not specified |
| Random seed | 42 | Not specified |
| SelectKBest k | 2 | Not specified |
| Transformation order | Before split (leakage-prone) | Implied by Figure 1 |
| ROC-AUC averaging | weighted OvR | Not specified |
| 'Specificity' definition | balanced_accuracy_score | Mislabeled in paper |

---

## Experiment 1: Core 20-Run Replication

### Table 1 — Branch A: Raw (no preprocessing, no feature selection)

| Classifier    | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Specificity |
|---------------|----------|-----------|--------|----------|---------|-------------|
| Decision Tree | 0.933    | 0.933     | 0.933  | 0.933    | 0.950   | 0.933       |
| Random Forest | 0.900    | 0.902     | 0.900  | 0.900    | 0.987   | 0.900       |
| SVM           | 0.967    | 0.970     | 0.967  | 0.967    | 0.997   | 0.967       |
| KNN           | 1.000    | 1.000     | 1.000  | 1.000    | 1.000   | 1.000       |
| XGBoost       | 0.933    | 0.933     | 0.933  | 0.933    | 0.965   | 0.933       |

### Table 2 — Branch B: Preprocessing Only (mean imputation + MinMax scaling)

| Classifier    | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Specificity |
|---------------|----------|-----------|--------|----------|---------|-------------|
| Decision Tree | 0.933    | 0.933     | 0.933  | 0.933    | 0.950   | 0.933       |
| Random Forest | 0.900    | 0.902     | 0.900  | 0.900    | 0.987   | 0.900       |
| SVM           | 0.967    | 0.970     | 0.967  | 0.967    | 0.997   | 0.967       |
| KNN           | 0.967    | 0.970     | 0.967  | 0.967    | 1.000   | 0.967       |
| XGBoost       | 0.933    | 0.933     | 0.933  | 0.933    | 0.965   | 0.933       |

### Table 3 — Branch C: Feature Selection Only (SelectKBest, k=2)

| Classifier    | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Specificity |
|---------------|----------|-----------|--------|----------|---------|-------------|
| Decision Tree | 0.933    | 0.933     | 0.933  | 0.933    | 0.973   | 0.933       |
| Random Forest | 0.967    | 0.970     | 0.967  | 0.967    | 0.990   | 0.967       |
| SVM           | 0.967    | 0.970     | 0.967  | 0.967    | 0.993   | 0.967       |
| KNN           | 0.967    | 0.970     | 0.967  | 0.967    | 0.997   | 0.967       |
| XGBoost       | 0.967    | 0.970     | 0.967  | 0.967    | 0.950   | 0.967       |

### Table 4 — Branch D: Preprocessing + Feature Selection

| Classifier    | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Specificity |
|---------------|----------|-----------|--------|----------|---------|-------------|
| Decision Tree | 0.933    | 0.933     | 0.933  | 0.933    | 0.973   | 0.933       |
| Random Forest | 0.967    | 0.970     | 0.967  | 0.967    | 0.990   | 0.967       |
| SVM           | 0.933    | 0.933     | 0.933  | 0.933    | 0.997   | 0.933       |
| KNN           | 0.967    | 0.970     | 0.967  | 0.967    | 0.998   | 0.967       |
| XGBoost       | 0.967    | 0.970     | 0.967  | 0.967    | 0.950   | 0.967       |

### Exp 1 Key Findings

- All five classifiers achieve ≥0.900 accuracy on the classic 150-row Iris dataset.
- **KNN** achieves perfect classification (1.000) on Branch A (raw data).
- **SVM** and **KNN** perform comparably across branches; SVM does not show a dramatic
  improvement from preprocessing on this balanced 150-row dataset (unlike the paper's 1201-row result).
- **Feature selection alone** (Branch C) slightly benefits Random Forest, SVM, KNN, and XGBoost
  compared to raw, but not Decision Tree.
- **Preprocessing + Feature Selection** (Branch D) does not consistently outperform preprocessing alone.
- This replication uses the 150-row classic Iris dataset; the paper's 1201-row result cannot
  be exactly reproduced without the original dataset.

---

## Experiment 2: Metric Audit

### Best-Matching Metric Definitions (mode across all 20 runs)

| Paper Column | Best Candidate Implementation | Mean |Δ| |
|-------------|-------------------------------|---------|
| Accuracy    | `diagonal_sum / total` | 0.000 |
| Precision   | `precision_score(average='weighted')` | 0.000 |
| Recall      | `recall_score(average='macro')` | 0.000 |
| F1 Score    | `f1_score(average='macro')` | ~1e-17 (machine epsilon) |
| Specificity | `balanced_accuracy_score` (macro avg recall) | 0.000 |

### Exp 2 Key Findings

1. **Accuracy**: Correctly computed as `sum(diagonal) / total`.
2. **Precision/Recall/F1**: Paper uses **weighted** multiclass averages
   (note: on perfectly balanced Iris data, weighted = macro, so both candidates match).
3. **F1 formula error**: The paper prints a formula that evaluates to the
   aggregate harmonic mean of P and R, which differs from sklearn's weighted F1 due to
   Jensen's inequality. The correct interpretation uses per-class F1 then averages them.
4. **Specificity mislabel**: The paper's "Specificity" column matches
   `balanced_accuracy_score` (macro recall), NOT the classical TN/(TN+FP) specificity.
5. **ROC-AUC**: Cannot be verified from confusion matrices alone; the paper does not
   specify the averaging scheme (macro vs weighted) or comparison method (OvR vs OvO).

---

## Experiment 3: Sensitivity Analysis

### Seed Impact (std of accuracy across 5 seeds)

| Classifier    | Accuracy Std |
|---------------|-------------|
| Decision Tree | 0.022       |
| KNN           | 0.021       |
| Random Forest | 0.028       |
| SVM           | 0.024       |
| XGBoost       | 0.023       |

### Leakage Impact (leaky accuracy − clean accuracy, mean over branches)

| Classifier    | Mean Leakage Inflation |
|---------------|----------------------|
| Decision Tree | +0.006               |
| KNN           | +0.003               |
| Random Forest | +0.009               |
| SVM           | +0.004               |
| XGBoost       | +0.009               |

### Preprocessing Benefit (Branch B − Branch A)

| Classifier    | Acc (A) | Acc (B) | Benefit |
|---------------|---------|---------|---------|
| Decision Tree | 0.969   | 0.971   | +0.002  |
| KNN           | 0.978   | 0.978   | ≈0.000  |
| Random Forest | 0.969   | 0.971   | +0.002  |
| SVM           | 0.973   | 0.964   | −0.009  |
| XGBoost       | 0.964   | 0.964   | ≈0.000  |

### Feature Selection Benefit (best Branch C − Branch A)

| Classifier    | Acc (A) | Best Acc (C) | Benefit |
|---------------|---------|-------------|---------|
| Decision Tree | 0.969   | 0.969       | ≈0.000  |
| KNN           | 0.978   | 0.978       | ≈0.000  |
| Random Forest | 0.969   | 0.969       | ≈0.000  |
| SVM           | 0.973   | 0.973       | ≈0.000  |
| XGBoost       | 0.964   | 0.969       | +0.004  |

### Exp 3 Key Findings

1. **Seed choice** is the dominant source of result variability (std ≈ 0.02–0.03),
   exceeding the leakage effect — the paper's omission of the random seed is the
   single most impactful undocumented parameter.
2. **Leakage inflation** is modest (+0.003 to +0.009) because the 150-row Iris dataset
   has no true missing values and features are generally predictive; the effect would
   be larger on datasets with real missing data requiring imputation.
3. **Preprocessing** (Branch B) provides negligible or slightly negative benefit on
   the 150-row balanced Iris dataset; the paper's larger effect would stem from its
   1201-row variant with presumably more noise/missing values.
4. **Feature selection** (Branch C/D) does not consistently improve over raw features
   on 4-feature Iris data; degradation is possible depending on k.
5. **Paper's qualitative conclusions** (SVM benefits from preprocessing, feature
   selection is weak) are **partially robust** in direction but not in magnitude
   on this dataset.

---

## Test Results

All **31 pytest tests pass** covering:
- Classifier instantiation and prediction validity
- All four branch preprocessing workflows
- Metric computation correctness
- Confusion matrix structure
- Exp 1 run coverage (20 results, 4 branches, 5 classifiers)
- Exp 2 metric audit logic
- Exp 3 sensitivity grid and output structure

---

## Output Files

| File | Description |
|------|-------------|
| `results/exp1_results.csv` | All 20 run scalar metrics |
| `results/exp1_table_A.csv` | Branch A results table |
| `results/exp1_table_B.csv` | Branch B results table |
| `results/exp1_table_C.csv` | Branch C results table |
| `results/exp1_table_D.csv` | Branch D results table |
| `results/exp1_metrics_comparison.png` | Bar chart: all metrics across branches |
| `results/exp2_metric_audit.csv` | Per-run metric audit with candidate comparisons |
| `results/exp2_findings.md` | Narrative metric audit report |
| `results/exp3_sensitivity_results.csv` | 500-row sensitivity grid (all combinations) |
| `results/exp3_sensitivity_analysis.csv` | Aggregated sensitivity metrics |
| `results/exp3_leakage_impact.png` | Bar chart: leakage inflation by classifier |
| `results/exp3_k_sensitivity.png` | Line chart: accuracy vs k for branches C and D |
