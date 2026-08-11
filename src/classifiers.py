"""Classifier factory for the Iris replication study.

Returns a fixed catalogue of five estimators with the exact hyper-parameters
reported in the paper.  All unspecified hyper-parameters keep their library
defaults so that results are straightforward to reproduce.
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_classifiers(random_state: int = 42) -> dict:
    """Return the five classifiers used in the paper.

    Each classifier is instantiated with the hyper-parameters stated in the
    paper.  Parameters not mentioned in the paper are left at their library
    defaults so that the configuration is fully reproducible without
    additional assumptions.

    Parameters
    ----------
    random_state:
        Seed forwarded to every estimator that accepts ``random_state``.
        Defaults to ``42`` to match the paper.

    Returns
    -------
    dict[str, sklearn-compatible estimator]
        Keys and their corresponding estimators:

        ``'Decision Tree'``
            ``DecisionTreeClassifier(random_state=random_state)``
        ``'Random Forest'``
            ``RandomForestClassifier(random_state=random_state)``
        ``'SVM'``
            ``SVC(probability=True, random_state=random_state)``
        ``'KNN'``
            ``KNeighborsClassifier()``  — no seed needed (deterministic)
        ``'XGBoost'``
            ``XGBClassifier`` configured for three-class soft-probability
            output with ``mlogloss`` evaluation metric.

    Notes
    -----
    XGBoost ``use_label_encoder=False``
        This flag was required in XGBoost < 2.0 to suppress a deprecation
        warning about automatic label encoding.  It is retained here for
        paper-faithful reproduction; XGBoost ≥ 2.0 silently ignores it.

    ``SVC(probability=True)``
        Enables ``predict_proba``, which is required for ROC-AUC computation.
        It uses Platt scaling internally and adds a small computational cost
        relative to a plain ``SVC``.
    """
    return {
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            random_state=random_state,
        ),
        "SVM": SVC(
            probability=True,
            random_state=random_state,
        ),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=random_state,
            verbosity=0,
        ),
    }
