"""Traditional machine learning model builders for the PD voice benchmark."""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def build_traditional_models(seed: int, rf_n_jobs: int = -1) -> dict[str, object]:
    """Instantiate linear, tree-ensemble, boosting, and kernel classifiers."""
    return {
        "LogReg": LogisticRegression(max_iter=2000, random_state=seed),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=seed, n_jobs=rf_n_jobs
        ),
        "HistGB": HistGradientBoostingClassifier(
            max_iter=100,
            max_features=0.3,
            l2_regularization=1.0,
            random_state=seed,
        ),
        "SVM_RBF": CalibratedClassifierCV(
            SVC(kernel="rbf", random_state=seed),
            cv=3,
            ensemble=False,
        ),
    }
