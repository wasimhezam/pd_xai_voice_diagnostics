"""Quantitative audit of XAI stability, leakage distortion, SHAP-LIME agreement, and faithfulness."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing.datasets import DatasetBundle
from src.models.benchmark import build_all_models
from src.xai_analysis.explainers import extract_lime_matrix, extract_positive_shap
from src.xai_analysis.grouped_shap import compare_raw_vs_grouped_stability


def compute_shap_lime_agreement(
    shap_mat: np.ndarray, lime_mat: np.ndarray, top_k: int = 5
) -> dict[str, float]:
    """Quantify instance-level Kendall tau and Top-k overlap between SHAP and LIME."""
    taus: list[float] = []
    overlaps: list[float] = []
    eff_k = min(top_k, shap_mat.shape[1])
    for i in range(shap_mat.shape[0]):
        s_abs = np.abs(shap_mat[i])
        l_abs = np.abs(lime_mat[i])
        if np.std(s_abs) > 1e-12 and np.std(l_abs) > 1e-12:
            taus.append(float(stats.kendalltau(s_abs, l_abs).statistic))
        top_s = set(np.argsort(s_abs)[::-1][:eff_k].tolist())
        top_l = set(np.argsort(l_abs)[::-1][:eff_k].tolist())
        overlaps.append(len(top_s & top_l) / eff_k)

    return {
        "n_instances": int(shap_mat.shape[0]),
        "kendall_tau_mean": float(np.mean(taus)) if taus else 0.0,
        "kendall_tau_sd": float(np.std(taus, ddof=1)) if len(taus) > 1 else 0.0,
        f"top{top_k}_overlap_mean": float(np.mean(overlaps)),
        f"top{top_k}_overlap_sd": float(np.std(overlaps, ddof=1)) if len(overlaps) > 1 else 0.0,
    }


def compute_deletion_faithfulness(
    estimator: object,
    X_eval_scaled: np.ndarray,
    attribution_matrix: np.ndarray,
    max_steps: int = 10,
    seed: int = 42,
    n_random_repeats: int = 5,
) -> dict[str, Any]:
    """Measure predicted-class comprehensiveness as top-k supporting features are masked to 0."""
    base_prob = estimator.predict_proba(X_eval_scaled)[:, 1]
    pred_pos = base_prob >= 0.5
    baseline_conf = np.where(pred_pos, base_prob, 1.0 - base_prob)
    # Signed attribution supporting the model's predicted class for each sample.
    signed_support = np.where(pred_pos[:, None], attribution_matrix, -attribution_matrix)

    n_eval, n_feat = X_eval_scaled.shape
    steps = min(max_steps, n_feat)
    rng = np.random.RandomState(seed)

    attr_drops = np.zeros(steps + 1, dtype=float)
    rand_drops = np.zeros(steps + 1, dtype=float)

    for k in range(1, steps + 1):
        X_masked = X_eval_scaled.copy()
        for row_i in range(n_eval):
            top_feats = np.argsort(signed_support[row_i])[::-1][:k]
            X_masked[row_i, top_feats] = 0.0
        p_masked = estimator.predict_proba(X_masked)[:, 1]
        conf_masked = np.where(pred_pos, p_masked, 1.0 - p_masked)
        attr_drops[k] = float(np.mean(baseline_conf - conf_masked))

        rand_trial_drops = []
        for _ in range(n_random_repeats):
            X_rand = X_eval_scaled.copy()
            for row_i in range(n_eval):
                rand_feats = rng.choice(n_feat, size=k, replace=False)
                X_rand[row_i, rand_feats] = 0.0
            p_rand = estimator.predict_proba(X_rand)[:, 1]
            conf_rand = np.where(pred_pos, p_rand, 1.0 - p_rand)
            rand_trial_drops.append(float(np.mean(baseline_conf - conf_rand)))
        rand_drops[k] = float(np.mean(rand_trial_drops))

    return {
        "n_evaluated": int(n_eval),
        "steps": list(range(steps + 1)),
        "attribution_prob_drop": attr_drops.tolist(),
        "random_prob_drop": rand_drops.tolist(),
        "aopc_attribution": float(np.mean(attr_drops[1:])),
        "aopc_random": float(np.mean(rand_drops[1:])),
        "aopc_excess_over_random": float(np.mean(attr_drops[1:] - rand_drops[1:])),
    }


def run_xai_audit_for_dataset(
    bundle: DatasetBundle,
    model_names: list[str],
    n_splits: int = 5,
    seed: int = 42,
    cluster_distance_threshold: float = 0.25,
    faithfulness_max_steps: int = 10,
    lime_num_samples: int = 500,
    run_lime: bool = True,
    max_lime_eval_per_fold: int | None = None,
) -> dict[str, Any]:
    """Run full XAI stability, leakage-shift, agreement, and faithfulness audit."""
    X_arr = bundle.X.to_numpy(dtype=float)
    y_arr = bundle.y
    groups = bundle.groups
    all_models = build_all_models(seed)

    group_splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    naive_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    dataset_report: dict[str, Any] = {
        "dataset": bundle.name,
        "models": {},
    }

    for model_name in model_names:
        estimator_proto = all_models[model_name]
        fold_shap_clean: list[np.ndarray] = []
        fold_shap_naive: list[np.ndarray] = []
        fold_lime_clean: list[np.ndarray] = []
        fold_shap_for_lime: list[np.ndarray] = []
        eval_scaled_clean: list[np.ndarray] = []
        eval_scaled_for_lime: list[np.ndarray] = []

        # 1. Clean subject-wise folds
        clean_estimators: list[object] = []
        for fold_idx, (tr_idx, te_idx) in enumerate(group_splitter.split(X_arr, y_arr, groups)):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_arr[tr_idx])
            X_te = scaler.transform(X_arr[te_idx])
            clf = clone(estimator_proto).fit(X_tr, y_arr[tr_idx])
            sv = extract_positive_shap(clf, X_tr, X_te, seed=seed + fold_idx)
            fold_shap_clean.append(sv)
            eval_scaled_clean.append(X_te)
            clean_estimators.append(clf)

            if run_lime:
                if max_lime_eval_per_fold is not None and len(X_te) > max_lime_eval_per_fold:
                    rng_sub = np.random.RandomState(seed + fold_idx)
                    sub_idx = np.sort(rng_sub.choice(len(X_te), size=max_lime_eval_per_fold, replace=False))
                else:
                    sub_idx = np.arange(len(X_te))
                lm = extract_lime_matrix(
                    clf, X_tr, X_te[sub_idx], bundle.feature_names,
                    num_samples=lime_num_samples, seed=seed + fold_idx,
                )
                fold_lime_clean.append(lm)
                fold_shap_for_lime.append(sv[sub_idx])
                eval_scaled_for_lime.append(X_te[sub_idx])

        # 2. Naive row-split folds (for leakage distortion comparison)
        for fold_idx, (tr_idx, te_idx) in enumerate(naive_splitter.split(X_arr, y_arr)):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_arr[tr_idx])
            X_te = scaler.transform(X_arr[te_idx])
            clf = clone(estimator_proto).fit(X_tr, y_arr[tr_idx])
            sv = extract_positive_shap(clf, X_tr, X_te, seed=seed + fold_idx)
            fold_shap_naive.append(sv)

        # Compare grouped vs raw stability under clean subject-wise folds
        grouped_comp = compare_raw_vs_grouped_stability(
            bundle,
            fold_shap_clean,
            distance_threshold=cluster_distance_threshold,
            top_k_list=[5, 10],
        )

        # Leakage distortion: mean |SHAP| under naive_row vs subject_wise
        global_clean = np.mean(
            np.vstack([np.mean(np.abs(m), axis=0) for m in fold_shap_clean]), axis=0
        )
        global_naive = np.mean(
            np.vstack([np.mean(np.abs(m), axis=0) for m in fold_shap_naive]), axis=0
        )
        leakage_rho = float(stats.spearmanr(global_clean, global_naive).statistic)
        top5_c = {bundle.feature_names[i] for i in np.argsort(global_clean)[::-1][:5]}
        top5_n = {bundle.feature_names[i] for i in np.argsort(global_naive)[::-1][:5]}
        top10_c = {bundle.feature_names[i] for i in np.argsort(global_clean)[::-1][:10]}
        top10_n = {bundle.feature_names[i] for i in np.argsort(global_naive)[::-1][:10]}

        # Faithfulness averaged across folds (SHAP, and LIME when enabled)
        shap_aopc_list = []
        shap_curve_list = []
        rand_curve_list = []
        for clf, X_te, sv in zip(clean_estimators, eval_scaled_clean, fold_shap_clean):
            f_res = compute_deletion_faithfulness(
                clf, X_te, sv, max_steps=faithfulness_max_steps, seed=seed
            )
            shap_aopc_list.append(f_res["aopc_excess_over_random"])
            shap_curve_list.append(f_res["attribution_prob_drop"])
            rand_curve_list.append(f_res["random_prob_drop"])

        model_entry: dict[str, Any] = {
            "stability_and_grouping": grouped_comp,
            "leakage_distortion_naive_vs_clean": {
                "global_spearman_rho": leakage_rho,
                "top5_jaccard": len(top5_c & top5_n) / len(top5_c | top5_n),
                "top10_jaccard": len(top10_c & top10_n) / len(top10_c | top10_n),
                "clean_top5": sorted(top5_c),
                "naive_top5": sorted(top5_n),
            },
            "shap_faithfulness": {
                "mean_aopc_excess": float(np.mean(shap_aopc_list)),
                "sd_aopc_excess": float(np.std(shap_aopc_list, ddof=1)) if len(shap_aopc_list) > 1 else 0.0,
                "mean_deletion_curve": np.mean(np.vstack(shap_curve_list), axis=0).tolist(),
                "mean_random_curve": np.mean(np.vstack(rand_curve_list), axis=0).tolist(),
            },
        }

        if run_lime and fold_lime_clean:
            all_shap = np.vstack(fold_shap_for_lime)
            all_lime = np.vstack(fold_lime_clean)
            model_entry["shap_vs_lime_agreement"] = compute_shap_lime_agreement(
                all_shap, all_lime, top_k=5
            )
            lime_aopc_list = []
            lime_curve_list = []
            for clf, X_te_sub, lm in zip(clean_estimators, eval_scaled_for_lime, fold_lime_clean):
                l_res = compute_deletion_faithfulness(
                    clf, X_te_sub, lm, max_steps=faithfulness_max_steps, seed=seed
                )
                lime_aopc_list.append(l_res["aopc_excess_over_random"])
                lime_curve_list.append(l_res["attribution_prob_drop"])
            model_entry["lime_faithfulness"] = {
                "mean_aopc_excess": float(np.mean(lime_aopc_list)),
                "sd_aopc_excess": float(np.std(lime_aopc_list, ddof=1)) if len(lime_aopc_list) > 1 else 0.0,
                "mean_deletion_curve": np.mean(np.vstack(lime_curve_list), axis=0).tolist(),
            }

        dataset_report["models"][model_name] = model_entry

    return dataset_report
