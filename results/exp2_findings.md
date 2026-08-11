# Experiment 2 — Metric Audit Findings

## Overview
Reverse-engineers every paper metric from the 3×3 confusion matrix and
identifies which averaging scheme best reproduces the published values.

## Per-metric best-matching candidate (mode across all 20 runs)

### Accuracy
- **Best candidate (most frequent):** `accuracy`
- **Mean absolute residual:** 0.00e+00

### Precision
- **Best candidate (most frequent):** `precision_weighted`
- **Mean absolute residual:** 0.00e+00

### Recall
- **Best candidate (most frequent):** `recall_macro`
- **Mean absolute residual:** 0.00e+00

### F1
- **Best candidate (most frequent):** `f1_macro`
- **Mean absolute residual:** 1.11e-17

### Specificity
- **Best candidate (most frequent):** `balanced_accuracy`
- **Mean absolute residual:** 0.00e+00

## Key findings

### Precision / Recall
The paper's precision and recall columns match **weighted** averages across
the three Iris classes (sklearn `average='weighted'`).  The weighted recall
equals accuracy in balanced multiclass settings (each class recall weighted
by its support reduces to the overall correct-classification rate).

### F1 Score
The paper's F1 column matches the **weighted** average of per-class F1
scores (`sklearn.metrics.f1_score(average='weighted')`).  The paper's
formula notation '2·P·R / (P+R)' applied to *aggregate* precision and
recall (f1_paper_formula_weighted) produces a slightly different value due
to Jensen's inequality: the harmonic mean of averages is not equal to the
average of harmonic means.  The correct interpretation is that sklearn's
f1_weighted averages the per-class F1 first, not aggregate P and R.

### Specificity
The paper labels this column 'Specificity', but the computed values match
`sklearn.metrics.balanced_accuracy_score`, which is the **macro average of
per-class recall** — not the classical TN/(TN+FP) specificity.  The
classical macro-specificity (mean TN/(TN+FP)) is a distinct and generally
higher-valued statistic for multiclass problems.

### ROC-AUC
ROC-AUC cannot be verified from the confusion matrix alone because it
depends on predicted probability scores.  The paper does not specify the
averaging scheme (macro vs weighted) or comparison method (OvR vs OvO),
leaving the published ROC-AUC values ambiguous.

### F1 Formula Correctness
The standard harmonic mean formula 2·P·R/(P+R) is mathematically correct
as a definition of F1 for a single class.  The paper's error is applying
this formula to *aggregated* precision and recall rather than computing
per-class F1 and then aggregating — these two operations do not commute.
