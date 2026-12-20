"""Quantitative audit of XAI stability, leakage distortion, SHAP-LIME agreement, and faithfulness."""

from __future__ import annotations

from typing import Any

from joblib import Parallel, delayed
import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing.datasets import DatasetBundle
from src.models.benchmark import build_all_models
from src.utils.statistics import holm_bonferroni, paired_difference_summary
from src.xai_analysis.explainers import extract_lime_matrix, extract_positive_shap
from src.xai_analysis.grouped_shap import (
    aggregate_shap_by_groups,
    build_physiological_groups,
    compare_raw_vs_grouped_stability,
)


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


def _baseline_row(n_feat: int, baseline_values: np.ndarray | None) -> np.ndarray:
    if baseline_values is None:
        return np.zeros(n_feat, dtype=float)
    arr = np.asarray(baseline_values, dtype=float)
    if arr.shape != (n_feat,):
        raise ValueError(f"Expected baseline shape ({n_feat},), got {arr.shape}")
    return arr


def compute_deletion_faithfulness(
    estimator: object,
    X_eval_scaled: np.ndarray,
    attribution_matrix: np.ndarray,
    max_steps: int = 10,
    seed: int = 42,
    n_random_repeats: int = 5,
    baseline_values: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure predicted-class comprehensiveness as top-k supporting features are masked."""
    base_prob = estimator.predict_proba(X_eval_scaled)[:, 1]
    pred_pos = base_prob >= 0.5
    baseline_conf = np.where(pred_pos, base_prob, 1.0 - base_prob)
    signed_support = np.where(pred_pos[:, None], attribution_matrix, -attribution_matrix)

    n_eval, n_feat = X_eval_scaled.shape
    ref = _baseline_row(n_feat, baseline_values)
    steps = min(max_steps, n_feat)
    rng = np.random.RandomState(seed)

    attr_drops = np.zeros(steps + 1, dtype=float)
    rand_drops = np.zeros(steps + 1, dtype=float)

    for k in range(1, steps + 1):
        X_masked = X_eval_scaled.copy()
        for row_i in range(n_eval):
            top_feats = np.argsort(signed_support[row_i])[::-1][:k]
            X_masked[row_i, top_feats] = ref[top_feats]
        p_masked = estimator.predict_proba(X_masked)[:, 1]
        conf_masked = np.where(pred_pos, p_masked, 1.0 - p_masked)
        attr_drops[k] = float(np.mean(baseline_conf - conf_masked))

        rand_trial_drops = []
        for _ in range(n_random_repeats):
            X_rand = X_eval_scaled.copy()
            for row_i in range(n_eval):
                rand_feats = rng.choice(n_feat, size=k, replace=False)
                X_rand[row_i, rand_feats] = ref[rand_feats]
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


def compute_insertion_faithfulness(
    estimator: object,
    X_eval_scaled: np.ndarray,
    attribution_matrix: np.ndarray,
    max_steps: int = 10,
    seed: int = 42,
    n_random_repeats: int = 5,
    baseline_values: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure predicted-class sufficiency as top-k supporting features are revealed from baseline."""
    n_eval, n_feat = X_eval_scaled.shape
    ref = _baseline_row(n_feat, baseline_values)
    X_base = np.tile(ref, (n_eval, 1))

    base_prob_full = estimator.predict_proba(X_eval_scaled)[:, 1]
    pred_pos = base_prob_full >= 0.5
    signed_support = np.where(pred_pos[:, None], attribution_matrix, -attribution_matrix)

    p_null = estimator.predict_proba(X_base)[:, 1]
    conf_null = np.where(pred_pos, p_null, 1.0 - p_null)

    steps = min(max_steps, n_feat)
    rng = np.random.RandomState(seed)
    attr_gains = np.zeros(steps + 1, dtype=float)
    rand_gains = np.zeros(steps + 1, dtype=float)

    for k in range(1, steps + 1):
        X_ins = X_base.copy()
        for row_i in range(n_eval):
            top_feats = np.argsort(signed_support[row_i])[::-1][:k]
            X_ins[row_i, top_feats] = X_eval_scaled[row_i, top_feats]
        p_ins = estimator.predict_proba(X_ins)[:, 1]
        conf_ins = np.where(pred_pos, p_ins, 1.0 - p_ins)
        attr_gains[k] = float(np.mean(conf_ins - conf_null))

        rand_trial_gains = []
        for _ in range(n_random_repeats):
            X_rand = X_base.copy()
            for row_i in range(n_eval):
                rand_feats = rng.choice(n_feat, size=k, replace=False)
                X_rand[row_i, rand_feats] = X_eval_scaled[row_i, rand_feats]
            p_rand = estimator.predict_proba(X_rand)[:, 1]
            conf_rand = np.where(pred_pos, p_rand, 1.0 - p_rand)
            rand_trial_gains.append(float(np.mean(conf_rand - conf_null)))
        rand_gains[k] = float(np.mean(rand_trial_gains))

    return {
        "n_evaluated": int(n_eval),
        "steps": list(range(steps + 1)),
        "attribution_prob_gain": attr_gains.tolist(),
        "random_prob_gain": rand_gains.tolist(),
        "aopc_insertion": float(np.mean(attr_gains[1:])),
        "aopc_insertion_random": float(np.mean(rand_gains[1:])),
        "aopc_insertion_excess": float(np.mean(attr_gains[1:] - rand_gains[1:])),
    }


def compute_grouped_deletion_faithfulness(
    estimator: object,
    X_eval_scaled: np.ndarray,
    shap_matrix: np.ndarray,
    feature_names: list[str],
    group_map: dict[str, list[str]],
    seed: int = 42,
    n_random_repeats: int = 5,
    baseline_values: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate causal deletion faithfulness when masking whole physiological families."""
    n_eval, n_feat = X_eval_scaled.shape
    ref = _baseline_row(n_feat, baseline_values)
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    grouped_sv, group_names = aggregate_shap_by_groups(shap_matrix, feature_names, group_map)
    group_indices = [[name_to_idx[m] for m in group_map[g]] for g in group_names]
    n_groups = len(group_names)

    base_prob = estimator.predict_proba(X_eval_scaled)[:, 1]
    pred_pos = base_prob >= 0.5
    baseline_conf = np.where(pred_pos, base_prob, 1.0 - base_prob)
    signed_group_support = np.where(pred_pos[:, None], grouped_sv, -grouped_sv)

    steps = max(1, n_groups - 1)  # Drop up to all-but-one family
    rng = np.random.RandomState(seed)
    group_drops = np.zeros(steps + 1, dtype=float)
    rand_drops = np.zeros(steps + 1, dtype=float)

    for m in range(1, steps + 1):
        X_masked = X_eval_scaled.copy()
        for row_i in range(n_eval):
            top_g = np.argsort(signed_group_support[row_i])[::-1][:m]
            feat_idxs = [idx for g in top_g for idx in group_indices[g]]
            X_masked[row_i, feat_idxs] = ref[feat_idxs]
        p_m = estimator.predict_proba(X_masked)[:, 1]
        conf_m = np.where(pred_pos, p_m, 1.0 - p_m)
        group_drops[m] = float(np.mean(baseline_conf - conf_m))

        rand_trials = []
        for _ in range(n_random_repeats):
            X_r = X_eval_scaled.copy()
            for row_i in range(n_eval):
                rand_g = rng.choice(n_groups, size=m, replace=False)
                feat_idxs = [idx for g in rand_g for idx in group_indices[g]]
                X_r[row_i, feat_idxs] = ref[feat_idxs]
            p_r = estimator.predict_proba(X_r)[:, 1]
            conf_r = np.where(pred_pos, p_r, 1.0 - p_r)
            rand_trials.append(float(np.mean(baseline_conf - conf_r)))
        rand_drops[m] = float(np.mean(rand_trials))

    return {
        "n_groups": int(n_groups),
        "steps": list(range(steps + 1)),
        "group_prob_drop": group_drops.tolist(),
        "random_group_drop": rand_drops.tolist(),
        "group_aopc_excess": float(np.mean(group_drops[1:] - rand_drops[1:])),
    }


def compute_randomization_sanity_check(
    estimator_proto: object,
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_eval_scaled: np.ndarray,
    trained_clf: object,
    trained_shap: np.ndarray,
    max_steps: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Verify via label-permutation data randomization (Adebayo et al., 2018) that
    attributions shift strongly (low rank rho) and lose faithfulness on the trained model.
    """
    rng = np.random.RandomState(seed + 991)
    y_shuffled = rng.permutation(y_train)
    rand_clf = clone(estimator_proto).fit(X_train_scaled, y_shuffled)
    rand_shap = extract_positive_shap(
        rand_clf, X_train_scaled, X_eval_scaled, seed=seed + 991, background_size=25
    )

    f_trained = compute_deletion_faithfulness(
        trained_clf, X_eval_scaled, trained_shap, max_steps=max_steps, seed=seed
    )
    f_rand_on_trained = compute_deletion_faithfulness(
        trained_clf, X_eval_scaled, rand_shap, max_steps=max_steps, seed=seed
    )

    imp_tr = np.mean(np.abs(trained_shap), axis=0)
    imp_rd = np.mean(np.abs(rand_shap), axis=0)
    rho = float(stats.spearmanr(imp_tr, imp_rd).statistic)
    if np.isnan(rho):
        rho = 0.0

    return {
        "trained_aopc_excess": float(f_trained["aopc_excess_over_random"]),
        "randomized_shap_on_trained_aopc_excess": float(f_rand_on_trained["aopc_excess_over_random"]),
        "importance_spearman_trained_vs_random": rho,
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
    max_shap_eval_per_fold: int | None = None,
    max_faith_eval_per_fold: int | None = 40,
    faithfulness_n_random: int = 3,
    background_size: int = 40,
    run_sanity: bool = True,
    rf_n_jobs: int = -1,
) -> dict[str, Any]:
    """Run single-seed XAI stability, leakage-shift, agreement, faithfulness & sanity audit."""
    X_arr = bundle.X.to_numpy(dtype=float)
    y_arr = bundle.y
    groups = bundle.groups
    all_models = build_all_models(seed, rf_n_jobs=rf_n_jobs)
    phys_map = build_physiological_groups(bundle)

    group_splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    naive_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    dataset_report: dict[str, Any] = {
        "dataset": bundle.name,
        "seed": int(seed),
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
        fold_medians_clean: list[np.ndarray] = []
        fold_train_clean: list[tuple[np.ndarray, np.ndarray]] = []
        clean_estimators: list[object] = []
        eff_max_shap = (
            min(max_shap_eval_per_fold or 12, 12)
            if (X_arr.shape[1] > 100 and model_name in {"SVM_RBF", "MLP"})
            else max_shap_eval_per_fold
        )
        eff_bg = (
            min(background_size, 15)
            if (X_arr.shape[1] > 100 and model_name in {"SVM_RBF", "MLP"})
            else background_size
        )

        # 1. Clean subject-wise folds
        for fold_idx, (tr_idx, te_idx) in enumerate(group_splitter.split(X_arr, y_arr, groups)):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_arr[tr_idx])
            X_te_full = scaler.transform(X_arr[te_idx])
            if eff_max_shap is not None and len(X_te_full) > eff_max_shap:
                rng_shap = np.random.RandomState(seed + 100 + fold_idx)
                shap_idx = np.sort(rng_shap.choice(len(X_te_full), size=eff_max_shap, replace=False))
                X_te = X_te_full[shap_idx]
            else:
                X_te = X_te_full

            clf = clone(estimator_proto).fit(X_tr, y_arr[tr_idx])
            sv = extract_positive_shap(
                clf, X_tr, X_te, seed=seed + fold_idx, background_size=eff_bg
            )
            fold_shap_clean.append(sv)
            eval_scaled_clean.append(X_te)
            fold_medians_clean.append(np.median(X_tr, axis=0))
            clean_estimators.append(clf)
            if fold_idx == 0:
                fold_train_clean.append((X_tr, y_arr[tr_idx]))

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
            X_te_full = scaler.transform(X_arr[te_idx])
            if eff_max_shap is not None and len(X_te_full) > eff_max_shap:
                rng_shap = np.random.RandomState(seed + 200 + fold_idx)
                shap_idx = np.sort(rng_shap.choice(len(X_te_full), size=eff_max_shap, replace=False))
                X_te = X_te_full[shap_idx]
            else:
                X_te = X_te_full
            clf = clone(estimator_proto).fit(X_tr, y_arr[tr_idx])
            sv = extract_positive_shap(
                clf, X_tr, X_te, seed=seed + fold_idx, background_size=eff_bg
            )
            fold_shap_naive.append(sv)

        grouped_comp = compare_raw_vs_grouped_stability(
            bundle,
            fold_shap_clean,
            distance_threshold=cluster_distance_threshold,
            top_k_list=[5, 10],
        )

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

        # Faithfulness averaged across folds (Zero deletion, Median deletion, Insertion, Group deletion)
        shap_aopc_list = []
        shap_med_aopc_list = []
        ins_aopc_list = []
        grp_aopc_list = []
        shap_curve_list = []
        ins_curve_list = []
        rand_curve_list = []
        for fold_i, (clf, X_te, sv, f_med) in enumerate(zip(
            clean_estimators, eval_scaled_clean, fold_shap_clean, fold_medians_clean
        )):
            if max_faith_eval_per_fold is not None and len(X_te) > max_faith_eval_per_fold:
                rng_f = np.random.RandomState(seed + 300 + fold_i)
                f_idx = np.sort(rng_f.choice(len(X_te), size=max_faith_eval_per_fold, replace=False))
                X_fe, sv_fe = X_te[f_idx], sv[f_idx]
            else:
                X_fe, sv_fe = X_te, sv

            f_zero = compute_deletion_faithfulness(
                clf, X_fe, sv_fe, max_steps=faithfulness_max_steps, seed=seed,
                n_random_repeats=faithfulness_n_random,
            )
            f_med_res = compute_deletion_faithfulness(
                clf, X_fe, sv_fe, max_steps=faithfulness_max_steps, seed=seed,
                n_random_repeats=faithfulness_n_random, baseline_values=f_med,
            )
            f_ins = compute_insertion_faithfulness(
                clf, X_fe, sv_fe, max_steps=faithfulness_max_steps, seed=seed,
                n_random_repeats=faithfulness_n_random,
            )
            f_grp = compute_grouped_deletion_faithfulness(
                clf, X_fe, sv_fe, bundle.feature_names, phys_map, seed=seed,
                n_random_repeats=faithfulness_n_random,
            )
            shap_aopc_list.append(f_zero["aopc_excess_over_random"])
            shap_med_aopc_list.append(f_med_res["aopc_excess_over_random"])
            ins_aopc_list.append(f_ins["aopc_insertion_excess"])
            grp_aopc_list.append(f_grp["group_aopc_excess"])
            shap_curve_list.append(f_zero["attribution_prob_drop"])
            ins_curve_list.append(f_ins["attribution_prob_gain"])
            rand_curve_list.append(f_zero["random_prob_drop"])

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
                "mean_median_mask_aopc_excess": float(np.mean(shap_med_aopc_list)),
                "mean_insertion_aopc_excess": float(np.mean(ins_aopc_list)),
                "mean_group_deletion_aopc_excess": float(np.mean(grp_aopc_list)),
                "mean_deletion_curve": np.mean(np.vstack(shap_curve_list), axis=0).tolist(),
                "mean_insertion_curve": np.mean(np.vstack(ins_curve_list), axis=0).tolist(),
                "mean_random_curve": np.mean(np.vstack(rand_curve_list), axis=0).tolist(),
            },
        }

        if run_sanity and fold_train_clean:
            X_tr0, y_tr0 = fold_train_clean[0]
            model_entry["randomization_sanity"] = compute_randomization_sanity_check(
                estimator_proto,
                X_tr0,
                y_tr0,
                eval_scaled_clean[0],
                clean_estimators[0],
                fold_shap_clean[0],
                max_steps=faithfulness_max_steps,
                seed=seed,
            )

        if run_lime and fold_lime_clean:
            all_shap = np.vstack(fold_shap_for_lime)
            all_lime = np.vstack(fold_lime_clean)
            model_entry["shap_vs_lime_agreement"] = compute_shap_lime_agreement(
                all_shap, all_lime, top_k=5
            )
            lime_aopc_list = []
            lime_ins_list = []
            lime_curve_list = []
            for clf, X_te_sub, lm in zip(clean_estimators, eval_scaled_for_lime, fold_lime_clean):
                l_res = compute_deletion_faithfulness(
                    clf, X_te_sub, lm, max_steps=faithfulness_max_steps, seed=seed,
                    n_random_repeats=faithfulness_n_random,
                )
                l_ins = compute_insertion_faithfulness(
                    clf, X_te_sub, lm, max_steps=faithfulness_max_steps, seed=seed,
                    n_random_repeats=faithfulness_n_random,
                )
                lime_aopc_list.append(l_res["aopc_excess_over_random"])
                lime_ins_list.append(l_ins["aopc_insertion_excess"])
                lime_curve_list.append(l_res["attribution_prob_drop"])
            model_entry["lime_faithfulness"] = {
                "mean_aopc_excess": float(np.mean(lime_aopc_list)),
                "sd_aopc_excess": float(np.std(lime_aopc_list, ddof=1)) if len(lime_aopc_list) > 1 else 0.0,
                "mean_insertion_aopc_excess": float(np.mean(lime_ins_list)),
                "mean_deletion_curve": np.mean(np.vstack(lime_curve_list), axis=0).tolist(),
            }

        dataset_report["models"][model_name] = model_entry

    return dataset_report


def run_multi_seed_xai_audit(
    bundle: DatasetBundle,
    model_names: list[str],
    seeds: list[int],
    n_splits: int = 5,
    cluster_distance_threshold: float = 0.25,
    faithfulness_max_steps: int = 10,
    lime_num_samples: int = 500,
    lime_models: set[str] | None = None,
    max_lime_eval_per_fold: int | None = None,
    max_shap_eval_per_fold: int | None = None,
    background_size: int = 40,
    n_jobs: int = 5,
) -> dict[str, Any]:
    """Run K-seed XAI audits in parallel to compute mean +/- SD metrics & Holm-corrected grouping tests."""
    rf_n_jobs = 1 if (n_jobs > 1 and len(seeds) > 1) else -1
    if n_jobs > 1 and len(seeds) > 1:
        per_seed_reports = Parallel(n_jobs=min(n_jobs, len(seeds)), verbose=5)(
            delayed(run_xai_audit_for_dataset)(
                bundle,
                model_names=model_names,
                n_splits=n_splits,
                seed=seed,
                cluster_distance_threshold=cluster_distance_threshold,
                faithfulness_max_steps=faithfulness_max_steps,
                lime_num_samples=lime_num_samples,
                run_lime=True,
                max_lime_eval_per_fold=max_lime_eval_per_fold,
                max_shap_eval_per_fold=max_shap_eval_per_fold,
                background_size=background_size,
                run_sanity=(s_idx == 0),
                rf_n_jobs=rf_n_jobs,
            )
            for s_idx, seed in enumerate(seeds)
        )
    else:
        per_seed_reports = []
        for s_idx, seed in enumerate(seeds):
            print(f"  [XAI] {bundle.name} seed {seed} ({s_idx + 1}/{len(seeds)})...", flush=True)
            rep = run_xai_audit_for_dataset(
                bundle,
                model_names=model_names,
                n_splits=n_splits,
                seed=seed,
                cluster_distance_threshold=cluster_distance_threshold,
                faithfulness_max_steps=faithfulness_max_steps,
                lime_num_samples=lime_num_samples,
                run_lime=True,
                max_lime_eval_per_fold=max_lime_eval_per_fold,
                max_shap_eval_per_fold=max_shap_eval_per_fold,
                background_size=background_size,
                run_sanity=(s_idx == 0),
                rf_n_jobs=rf_n_jobs,
            )
            per_seed_reports.append(rep)

    summary_models: dict[str, Any] = {}
    paired_tests: list[dict[str, Any]] = []
    base = per_seed_reports[0]["models"]

    for model_name in model_names:
        if lime_models is not None and model_name not in lime_models:
            pass
        raw_rhos = [r["models"][model_name]["stability_and_grouping"]["raw_features"]["mean_spearman_rho"] for r in per_seed_reports]
        raw_j5 = [r["models"][model_name]["stability_and_grouping"]["raw_features"]["top5_jaccard_mean"] for r in per_seed_reports]
        clu_rhos = [r["models"][model_name]["stability_and_grouping"]["correlation_clusters"]["mean_spearman_rho"] for r in per_seed_reports]
        fam_rhos = [r["models"][model_name]["stability_and_grouping"]["physiological_families"]["mean_spearman_rho"] for r in per_seed_reports]
        fam_j3 = [r["models"][model_name]["stability_and_grouping"]["physiological_families"]["top3_jaccard_mean"] for r in per_seed_reports]
        del_aopcs = [r["models"][model_name]["shap_faithfulness"]["mean_aopc_excess"] for r in per_seed_reports]
        med_aopcs = [r["models"][model_name]["shap_faithfulness"]["mean_median_mask_aopc_excess"] for r in per_seed_reports]
        ins_aopcs = [r["models"][model_name]["shap_faithfulness"]["mean_insertion_aopc_excess"] for r in per_seed_reports]
        grp_aopcs = [r["models"][model_name]["shap_faithfulness"]["mean_group_deletion_aopc_excess"] for r in per_seed_reports]

        fam_vs_raw = paired_difference_summary(fam_rhos, raw_rhos)
        clu_vs_raw = paired_difference_summary(clu_rhos, raw_rhos)
        paired_tests.append({
            "dataset": bundle.name,
            "model": model_name,
            "contrast": "family_rho_minus_raw_rho",
            **fam_vs_raw,
        })
        paired_tests.append({
            "dataset": bundle.name,
            "model": model_name,
            "contrast": "cluster_rho_minus_raw_rho",
            **clu_vs_raw,
        })

        # Clone first seed structure and enrich with K-seed mean +/- SD
        entry = dict(base[model_name])
        entry["multi_seed_summary"] = {
            "n_seeds": len(seeds),
            "raw_rho_mean": float(np.mean(raw_rhos)),
            "raw_rho_sd": float(np.std(raw_rhos, ddof=1)) if len(seeds) > 1 else 0.0,
            "raw_top5_jaccard_mean": float(np.mean(raw_j5)),
            "cluster_rho_mean": float(np.mean(clu_rhos)),
            "cluster_rho_sd": float(np.std(clu_rhos, ddof=1)) if len(seeds) > 1 else 0.0,
            "family_rho_mean": float(np.mean(fam_rhos)),
            "family_rho_sd": float(np.std(fam_rhos, ddof=1)) if len(seeds) > 1 else 0.0,
            "family_top3_jaccard_mean": float(np.mean(fam_j3)),
            "shap_del_aopc_mean": float(np.mean(del_aopcs)),
            "shap_del_aopc_sd": float(np.std(del_aopcs, ddof=1)) if len(seeds) > 1 else 0.0,
            "shap_median_del_aopc_mean": float(np.mean(med_aopcs)),
            "shap_ins_aopc_mean": float(np.mean(ins_aopcs)),
            "shap_ins_aopc_sd": float(np.std(ins_aopcs, ddof=1)) if len(seeds) > 1 else 0.0,
            "group_del_aopc_mean": float(np.mean(grp_aopcs)),
            "group_del_aopc_sd": float(np.std(grp_aopcs, ddof=1)) if len(seeds) > 1 else 0.0,
        }
        if "lime_faithfulness" in base[model_name]:
            lime_d = [r["models"][model_name]["lime_faithfulness"]["mean_aopc_excess"] for r in per_seed_reports]
            lime_i = [r["models"][model_name]["lime_faithfulness"]["mean_insertion_aopc_excess"] for r in per_seed_reports]
            taus = [r["models"][model_name]["shap_vs_lime_agreement"]["kendall_tau_mean"] for r in per_seed_reports]
            ov5 = [r["models"][model_name]["shap_vs_lime_agreement"]["top5_overlap_mean"] for r in per_seed_reports]
            entry["multi_seed_summary"].update({
                "lime_del_aopc_mean": float(np.mean(lime_d)),
                "lime_del_aopc_sd": float(np.std(lime_d, ddof=1)) if len(seeds) > 1 else 0.0,
                "lime_ins_aopc_mean": float(np.mean(lime_i)),
                "shap_lime_tau_mean": float(np.mean(taus)),
                "shap_lime_tau_sd": float(np.std(taus, ddof=1)) if len(seeds) > 1 else 0.0,
                "shap_lime_top5_overlap_mean": float(np.mean(ov5)),
            })
        summary_models[model_name] = entry

    for contrast in ("family_rho_minus_raw_rho", "cluster_rho_minus_raw_rho"):
        idxs = [i for i, r in enumerate(paired_tests) if r["contrast"] == contrast]
        adj = holm_bonferroni([paired_tests[i]["p_value"] for i in idxs])
        for i, p_h in zip(idxs, adj):
            paired_tests[i]["p_holm"] = p_h

    return {
        "dataset": bundle.name,
        "seeds": [int(s) for s in seeds],
        "models": summary_models,
        "paired_tests": paired_tests,
    }
