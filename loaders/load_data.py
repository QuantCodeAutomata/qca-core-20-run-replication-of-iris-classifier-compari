"""Iris dataset loader.

Loads the Iris dataset from a local CSV file at /tmp/iris.csv. The file is
kept outside the repository and is never committed to version control. If the
file is absent the function falls back to sklearn's bundled dataset so that all
downstream code continues to work in any environment.
"""

import numpy as np
import pandas as pd


# Fixed class ordering used for integer label encoding.
_CLASS_NAMES: list[str] = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
_CLASS_MAP: dict[str, int] = {name: idx for idx, name in enumerate(_CLASS_NAMES)}


def load_iris_data(
    data_path: str = "/tmp/iris.csv",
) -> tuple[np.ndarray, np.ndarray, list, list]:
    """Load the Iris dataset and return arrays ready for modelling.

    Reads *data_path* (a CSV whose last column contains string class labels)
    and encodes the three Iris classes as integers:

    =========  =====  ===============
    String     Int    Meaning
    =========  =====  ===============
    Iris-setosa       0  Setosa
    Iris-versicolor   1  Versicolor
    Iris-virginica    2  Virginica
    =========  =====  ===============

    If *data_path* does not exist the function falls back to
    ``sklearn.datasets.load_iris``.  The returned arrays are identical in
    shape and dtype regardless of the source.

    Parameters
    ----------
    data_path:
        Absolute path to the Iris CSV file.  Defaults to ``/tmp/iris.csv``.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 4)
        Feature matrix (float64).
    y : np.ndarray, shape (n_samples,)
        Integer class labels (0, 1, or 2).
    feature_names : list[str]
        Names of the four feature columns.
    class_names : list[str]
        Ordered class label strings corresponding to integer values 0-2.
    """
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        return _load_from_sklearn()

    feature_names: list[str] = list(df.columns[:-1])
    X: np.ndarray = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y: np.ndarray = df.iloc[:, -1].map(_CLASS_MAP).to_numpy(dtype=int)

    return X, y, feature_names, _CLASS_NAMES


def _load_from_sklearn() -> tuple[np.ndarray, np.ndarray, list, list]:
    """Fallback loader that wraps ``sklearn.datasets.load_iris``."""
    from sklearn.datasets import load_iris  # local import to keep dependency optional

    iris = load_iris()
    X: np.ndarray = iris.data.astype(np.float64)
    y: np.ndarray = iris.target.astype(int)
    feature_names: list[str] = list(iris.feature_names)
    return X, y, feature_names, _CLASS_NAMES
