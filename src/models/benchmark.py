"""Within-dataset leakage ablation and cross-dataset transfer benchmark."""

from __future__ import annotations

from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.data_preprocessing.datasets import DatasetBundle
from src.models.deep_learning.mlp_classifier import build_mlp_model
from src.models.traditional_ml.classifiers import build_traditional_models
from src.utils.statistics import holm_bonferroni, paired_difference_summary

REGIMES: tuple[str, ...] = (
    "naive_presplit_smote",
    "naive_row",
    "subject_wise",
    "subject_wise_smote",
    "subject_wise_weighted",
)


def build_all_models(seed: int, rf_n_jobs: int = -1) -> dict[str, object]:
    """Combine traditional ML and neural network baseline estimators."""
    models = build_traditional_models(seed, rf_n_jobs=rf_n_jobs)
    models["MLP"] = build_mlp_model(seed)
    return models


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Compute discrimination, class-balance, and probability-calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def aggregate_subject_probabilities(
    y_true: np.ndarray, y_prob: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average predicted probabilities across repeated recordings of each subject."""
    frame = pd.DataFrame({"group": groups, "y": y_true, "prob": y_prob})
    grouped = frame.groupby("group", sort=False).mean()
    return grouped["y"].to_numpy(dtype=int), grouped["prob"].to_numpy(dtype=float)


def fit_predict_oof(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    estimator: object,
    splitter: object,
    resampling: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate out-of-fold probabilities for one CV regime without train/test leakage."""
    oof_prob = np.zeros(len(y), dtype=float)
    split_iter = (
        splitter.split(X, y, groups)
        if groups is not None
        else splitter.split(X, y)
    )
    for fold_idx, (train_idx, test_idx) in enumerate(split_iter):
        clf = clone(estimator)
        if resampling == "infold_smote":
            pipe = ImbPipeline([
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=seed + fold_idx)),
                ("clf", clf),
            ])
            pipe.fit(X[train_idx], y[train_idx])
        elif resampling == "sample_weight":
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
            weights = compute_sample_weight("balanced", y[train_idx])
            pipe.fit(X[train_idx], y[train_idx], clf__sample_weight=weights)
        else:
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
            pipe.fit(X[train_idx], y[train_idx])
        oof_prob[test_idx] = pipe.predict_proba(X[test_idx])[:, 1]
    return y, oof_prob


def evaluate_single_repeat(
    bundle: DatasetBundle,
    estimator: object,
    regime: str,
    n_splits: int,
    seed: int,
    threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Run one cross-validation repeat for a specified dataset, model, and regime."""
    X_arr = bundle.X.to_numpy(dtype=float)
    y_arr = bundle.y
    groups = bundle.groups

    if regime == "naive_presplit_smote":
        X_res, y_res = SMOTE(random_state=seed).fit_resample(X_arr, y_arr)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        y_eval, oof_prob = fit_predict_oof(
            X_res, y_res, None, estimator, splitter, "none", seed
        )
        return {"recording": compute_metrics(y_eval, oof_prob, threshold)}

    if regime == "naive_row":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        y_eval, oof_prob = fit_predict_oof(
            X_arr, y_arr, None, estimator, splitter, "none", seed
        )
        return {"recording": compute_metrics(y_eval, oof_prob, threshold)}

    resampling_map = {
        "subject_wise": "none",
        "subject_wise_smote": "infold_smote",
        "subject_wise_weighted": "sample_weight",
    }
    if regime not in resampling_map:
        raise ValueError(f"Unsupported validation regime: {regime}")

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_eval, oof_prob = fit_predict_oof(
        X_arr, y_arr, groups, estimator, splitter, resampling_map[regime], seed
    )
    rec = compute_metrics(y_eval, oof_prob, threshold)
    subj_y, subj_prob = aggregate_subject_probabilities(y_eval, oof_prob, groups)
    subj = compute_metrics(subj_y, subj_prob, threshold)
    return {"recording": rec, "subject": subj}


def _run_seed_bundle(
    bundle: DatasetBundle,
    seed: int,
    n_splits: int,
    threshold: float,
    rf_n_jobs: int,
) -> list[dict[str, Any]]:
    """Run all models and validation regimes for one random seed."""
    seed_records: list[dict[str, Any]] = []
    for model_name, estimator in build_all_models(seed, rf_n_jobs=rf_n_jobs).items():
        for regime in REGIMES:
            res = evaluate_single_repeat(
                bundle, estimator, regime, n_splits, seed, threshold
            )
            row: dict[str, Any] = {
                "seed": seed,
                "model": model_name,
                "regime": regime,
            }
            for k, v in res["recording"].items():
                row[k] = v
            if "subject" in res:
                for k, v in res["subject"].items():
                    row[f"subj_{k}"] = v
            seed_records.append(row)
    return seed_records


def run_within_dataset_benchmark(
    bundle: DatasetBundle,
    seeds: list[int],
    n_splits: int = 5,
    threshold: float = 0.5,
    n_jobs: int = 4,
) -> dict[str, Any]:
    """Benchmark all models and regimes across repeated CV seeds on one dataset."""
    rf_n_jobs = 1 if n_jobs > 1 else -1
    if n_jobs > 1 and len(seeds) > 1:
        batches = Parallel(n_jobs=min(n_jobs, len(seeds)))(
            delayed(_run_seed_bundle)(bundle, seed, n_splits, threshold, rf_n_jobs)
            for seed in seeds
        )
        records = [row for batch in batches for row in batch]
    else:
        records = [
            row
            for seed in seeds
            for row in _run_seed_bundle(bundle, seed, n_splits, threshold, rf_n_jobs)
        ]

    df = pd.DataFrame(records)
    summary_rows: list[dict[str, Any]] = []
    metric_keys = [
        "accuracy", "balanced_accuracy", "sensitivity",
        "specificity", "roc_auc", "pr_auc", "f1", "mcc", "brier",
    ]
    model_names = list(build_all_models(seeds[0]).keys())
    for model_name in model_names:
        for regime in REGIMES:
            sub = df[(df["model"] == model_name) & (df["regime"] == regime)]
            entry: dict[str, Any] = {"model": model_name, "regime": regime}
            for m in metric_keys:
                entry[f"{m}_mean"] = float(sub[m].mean())
                entry[f"{m}_sd"] = float(sub[m].std(ddof=1)) if len(sub) > 1 else 0.0
                if f"subj_{m}" in sub and sub[f"subj_{m}"].notna().all():
                    entry[f"subj_{m}_mean"] = float(sub[f"subj_{m}"].mean())
                    entry[f"subj_{m}_sd"] = (
                        float(sub[f"subj_{m}"].std(ddof=1)) if len(sub) > 1 else 0.0
                    )
            summary_rows.append(entry)

    comparisons = [
        ("naive_row_minus_subject_wise", "naive_row", "subject_wise"),
        ("presplit_smote_minus_infold_smote", "naive_presplit_smote", "subject_wise_smote"),
        ("subject_wise_weighted_minus_unweighted", "subject_wise_weighted", "subject_wise"),
    ]
    paired_rows: list[dict[str, Any]] = []
    for model_name in model_names:
        for label, reg_a, reg_b in comparisons:
            sub_a = df[(df["model"] == model_name) & (df["regime"] == reg_a)].sort_values("seed")
            sub_b = df[(df["model"] == model_name) & (df["regime"] == reg_b)].sort_values("seed")
            bal_stats = paired_difference_summary(sub_a["balanced_accuracy"], sub_b["balanced_accuracy"])
            auc_stats = paired_difference_summary(sub_a["roc_auc"], sub_b["roc_auc"])
            paired_rows.append({
                "model": model_name,
                "comparison": label,
                "balanced_accuracy": bal_stats,
                "roc_auc": auc_stats,
            })

    # Apply Holm-Bonferroni correction within each comparison family across the 5 models.
    for label, _, _ in comparisons:
        idxs = [i for i, r in enumerate(paired_rows) if r["comparison"] == label]
        ba_adj = holm_bonferroni([paired_rows[i]["balanced_accuracy"]["p_value"] for i in idxs])
        auc_adj = holm_bonferroni([paired_rows[i]["roc_auc"]["p_value"] for i in idxs])
        for i, p_ba, p_auc in zip(idxs, ba_adj, auc_adj):
            paired_rows[i]["balanced_accuracy"]["p_holm"] = p_ba
            paired_rows[i]["roc_auc"]["p_holm"] = p_auc

    return {
        "dataset": bundle.name,
        "n_recordings": int(len(bundle.y)),
        "n_subjects": int(len(np.unique(bundle.groups))),
        "raw_repeats": records,
        "summary": summary_rows,
        "paired_tests": paired_rows,
    }


def run_cross_dataset_transfer(
    ox16: DatasetBundle,
    sk16: DatasetBundle,
    seed: int = 42,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Evaluate Oxford <-> Sakar transfer under strict train-only vs. per-cohort scaling."""
    results: list[dict[str, Any]] = []
    directions = [(ox16, sk16, "Oxford_to_Sakar"), (sk16, ox16, "Sakar_to_Oxford")]
    for train_ds, test_ds, direction in directions:
        X_tr = train_ds.X.to_numpy(dtype=float)
        X_te = test_ds.X.to_numpy(dtype=float)
        for scaling_mode in ("train_only_scaler", "per_cohort_transductive_scaler"):
            scaler_tr = StandardScaler().fit(X_tr)
            X_tr_s = scaler_tr.transform(X_tr)
            if scaling_mode == "train_only_scaler":
                X_te_s = scaler_tr.transform(X_te)
            else:
                X_te_s = StandardScaler().fit_transform(X_te)

            for model_name, estimator in build_all_models(seed).items():
                clf = clone(estimator)
                clf.fit(X_tr_s, train_ds.y)
                prob = clf.predict_proba(X_te_s)[:, 1]
                rec_m = compute_metrics(test_ds.y, prob, threshold)
                subj_y, subj_p = aggregate_subject_probabilities(
                    test_ds.y, prob, test_ds.groups
                )
                subj_m = compute_metrics(subj_y, subj_p, threshold)
                results.append({
                    "direction": direction,
                    "scaling_mode": scaling_mode,
                    "model": model_name,
                    **{f"rec_{k}": v for k, v in rec_m.items()},
                    **{f"subj_{k}": v for k, v in subj_m.items()},
                })
    return results
