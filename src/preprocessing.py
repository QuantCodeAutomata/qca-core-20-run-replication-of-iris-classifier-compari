"""Preprocessing pipelines for the four experimental branches.

Branch definitions
------------------
A — No preprocessing or feature selection (raw split).
B — Preprocessing only: mean imputation followed by Min-Max scaling.
C — Feature selection only: ``SelectKBest`` with ``mutual_info_classif``.
D — Preprocessing **and** feature selection (B then C).

Data-leakage modes
------------------
The paper fits all transformers on the **full** dataset before splitting into
train/test sets.  This leaks test-set statistics (means, min/max values,
mutual-information scores) into the training process, which is methodologically
incorrect but faithfully reproduced by ``leakage_free=False`` (the default).

Setting ``leakage_free=True`` corrects the pipeline: the train/test split is
performed first and transformers are fit exclusively on ``X_train`` via a
``sklearn.pipeline.Pipeline``.  The test set is only transformed (never used
for fitting), eliminating the leakage.  Results will differ from the paper
when this mode is used, but the evaluation will be statistically valid.
"""

import numpy as np
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


def get_branch_datasets(
    X: np.ndarray,
    y: np.ndarray,
    branch: str,
    k: int = 2,
    random_state: int = 42,
    test_size: float = 0.2,
    stratify: bool = True,
    leakage_free: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare train/test arrays for one of the four experimental branches.

    Parameters
    ----------
    X:
        Raw feature matrix, shape ``(n_samples, n_features)``.
    y:
        Integer class labels, shape ``(n_samples,)``.
    branch:
        One of ``'A'``, ``'B'``, ``'C'``, or ``'D'``.  See module docstring
        for definitions.
    k:
        Number of top features retained by ``SelectKBest`` (branches C and D).
        Defaults to ``2``.
    random_state:
        Seed for ``train_test_split``.  Defaults to ``42``.
    test_size:
        Fraction of samples reserved for the test set.  Defaults to ``0.2``.
    stratify:
        If ``True`` (default), the split preserves the class distribution.
        Pass ``False`` to match a paper that did not stratify.
    leakage_free:
        Controls the transformer-fitting strategy (see module docstring):

        ``False`` *(paper-faithful, default)*
            Transformers are fit on the **full** ``X`` before the split.
            This replicates the implicit leakage present in the paper.

        ``True`` *(methodologically correct)*
            The train/test split is performed first; a
            ``sklearn.pipeline.Pipeline`` then fits transformers on
            ``X_train`` only.  ``X_test`` is only transformed, never seen
            during fitting.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
        Processed splits ready for model training and evaluation.

    Raises
    ------
    ValueError
        If *branch* is not one of ``'A'``, ``'B'``, ``'C'``, ``'D'``.

    Notes
    -----
    ``SelectKBest(mutual_info_classif)``
        ``mutual_info_classif`` uses a k-nearest-neighbour estimator that
        involves randomness internally.  ``SelectKBest`` does not expose a
        ``random_state`` parameter; set ``numpy.random.seed`` globally before
        calling this function when exact reproducibility of branch C/D is
        required.
    """
    if branch not in {"A", "B", "C", "D"}:
        raise ValueError(f"branch must be 'A', 'B', 'C', or 'D'; got {branch!r}")

    stratify_arr = y if stratify else None

    if branch == "A":
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_arr,
        )

    if leakage_free:
        return _leakage_free_split(X, y, branch, k, random_state, test_size, stratify_arr)
    return _paper_faithful_split(X, y, branch, k, random_state, test_size, stratify_arr)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_pipeline(branch: str, k: int) -> Pipeline:
    """Construct the sklearn Pipeline for a given branch."""
    imputer = SimpleImputer(strategy="mean")
    scaler = MinMaxScaler()
    selector = SelectKBest(score_func=mutual_info_classif, k=k)

    if branch == "B":
        steps = [("imputer", imputer), ("scaler", scaler)]
    elif branch == "C":
        steps = [("selector", selector)]
    else:  # D
        steps = [("imputer", imputer), ("scaler", scaler), ("selector", selector)]

    return Pipeline(steps)


def _paper_faithful_split(
    X: np.ndarray,
    y: np.ndarray,
    branch: str,
    k: int,
    random_state: int,
    test_size: float,
    stratify_arr,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit transformers on full X *before* splitting (leakage_free=False)."""
    pipeline = _build_pipeline(branch, k)
    # Pipeline.fit_transform forwards y to any step whose fit() accepts it,
    # which is needed for the SelectKBest scorer.
    X_transformed = pipeline.fit_transform(X, y)
    return train_test_split(
        X_transformed, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arr,
    )


def _leakage_free_split(
    X: np.ndarray,
    y: np.ndarray,
    branch: str,
    k: int,
    random_state: int,
    test_size: float,
    stratify_arr,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split first, then fit transformers on X_train only (leakage_free=True)."""
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arr,
    )
    pipeline = _build_pipeline(branch, k)
    X_train = pipeline.fit_transform(X_train_raw, y_train)
    X_test = pipeline.transform(X_test_raw)
    return X_train, X_test, y_train, y_test
