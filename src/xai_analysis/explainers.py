"""Unified SHAP and LIME attribution extractors across tabular classifiers."""

from __future__ import annotations

from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import shap
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def extract_positive_shap(
    estimator: object,
    X_train_scaled: np.ndarray,
    X_eval_scaled: np.ndarray,
    seed: int = 42,
    background_size: int = 40,
) -> np.ndarray:
    """Compute positive-class SHAP attributions of shape (n_eval, n_features)."""
    if isinstance(estimator, LogisticRegression):
        explainer = shap.LinearExplainer(estimator, X_train_scaled)
        vals = np.asarray(explainer.shap_values(X_eval_scaled), dtype=float)
        return vals

    if isinstance(estimator, (RandomForestClassifier, HistGradientBoostingClassifier)):
        explainer = shap.TreeExplainer(estimator)
        sv = explainer.shap_values(X_eval_scaled)
        if isinstance(sv, list):
            return np.asarray(sv[1], dtype=float)
        arr = np.asarray(sv, dtype=float)
        if arr.ndim == 3:
            return arr[:, :, 1]
        return arr

    rng = np.random.RandomState(seed)
    n_bg = min(background_size, len(X_train_scaled))
    bg_idx = rng.choice(len(X_train_scaled), size=n_bg, replace=False)
    background = X_train_scaled[bg_idx]
    explainer = shap.Explainer(
        lambda z: estimator.predict_proba(z)[:, 1],
        background,
        seed=seed,
    )
    max_evals = max(500, 2 * X_eval_scaled.shape[1] + 1)
    explanation = explainer(X_eval_scaled, max_evals=max_evals)
    return np.asarray(explanation.values, dtype=float)


def extract_lime_matrix(
    estimator: object,
    X_train_scaled: np.ndarray,
    X_eval_scaled: np.ndarray,
    feature_names: list[str],
    num_samples: int = 500,
    seed: int = 42,
) -> np.ndarray:
    """Compute local LIME positive-class weights of shape (n_eval, n_features)."""
    lime_exp = LimeTabularExplainer(
        X_train_scaled,
        feature_names=feature_names,
        class_names=["Healthy", "PD"],
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )
    n_eval, n_feat = X_eval_scaled.shape
    weights = np.zeros((n_eval, n_feat), dtype=float)
    for idx in range(n_eval):
        exp = lime_exp.explain_instance(
            X_eval_scaled[idx],
            estimator.predict_proba,
            num_features=n_feat,
            num_samples=num_samples,
            labels=(1,),
        )
        for feat_idx, w in exp.local_exp[1]:
            weights[idx, int(feat_idx)] = float(w)
    return weights
