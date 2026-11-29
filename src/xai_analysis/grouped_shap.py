"""Collinearity-aware grouped Shapley attribution and stability evaluation."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats

from src.data_preprocessing.collinearity import cluster_collinear_features
from src.data_preprocessing.datasets import (
    OXFORD_FAMILIES,
    DatasetBundle,
    assign_sakar_family,
)


def compute_fold_ranking_stability(
    fold_importances: list[np.ndarray],
    labels: list[str],
    top_k_list: list[int] = [5, 10],
) -> dict[str, Any]:
    """Measure pairwise Spearman rank correlation and Top-k Jaccard across CV folds."""
    n_folds = len(fold_importances)
    rhos = [
        float(stats.spearmanr(fold_importances[i], fold_importances[j]).statistic)
        for i, j in combinations(range(n_folds), 2)
    ]
    out: dict[str, Any] = {
        "n_groups_or_features": len(labels),
        "mean_spearman_rho": float(np.mean(rhos)),
        "min_spearman_rho": float(np.min(rhos)),
        "std_spearman_rho": float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0,
    }
    for k in top_k_list:
        eff_k = min(k, len(labels))
        top_sets = [
            {labels[idx] for idx in np.argsort(imp)[::-1][:eff_k]}
            for imp in fold_importances
        ]
        jaccards = [
            len(top_sets[i] & top_sets[j]) / len(top_sets[i] | top_sets[j])
            for i, j in combinations(range(n_folds), 2)
        ]
        out[f"top{k}_jaccard_mean"] = float(np.mean(jaccards))
        out[f"top{k}_jaccard_min"] = float(np.min(jaccards))

    overall_mean = np.mean(np.vstack(fold_importances), axis=0)
    ranking = [
        (labels[idx], float(overall_mean[idx]))
        for idx in np.argsort(overall_mean)[::-1]
    ]
    out["overall_ranking"] = ranking[:10]
    return out


def aggregate_shap_by_groups(
    shap_matrix: np.ndarray,
    feature_names: list[str],
    group_map: dict[str, list[str]],
) -> tuple[np.ndarray, list[str]]:
    """Sum signed SHAP attributions inside each feature group (Shapley additivity)."""
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    group_names = list(group_map.keys())
    grouped = np.zeros((shap_matrix.shape[0], len(group_names)), dtype=float)
    for g_idx, g_name in enumerate(group_names):
        member_idxs = [name_to_idx[m] for m in group_map[g_name]]
        grouped[:, g_idx] = np.sum(shap_matrix[:, member_idxs], axis=1)
    return grouped, group_names


def build_physiological_groups(bundle: DatasetBundle) -> dict[str, list[str]]:
    """Group features into established vocal-biomarker physiological families."""
    groups: dict[str, list[str]] = {}
    for feat in bundle.feature_names:
        if bundle.name.startswith("Oxford"):
            fam = OXFORD_FAMILIES[feat]
        else:
            fam = assign_sakar_family(feat)
        groups.setdefault(fam, []).append(feat)
    return groups


def compare_raw_vs_grouped_stability(
    bundle: DatasetBundle,
    fold_shap_matrices: list[np.ndarray],
    distance_threshold: float = 0.25,
    top_k_list: list[int] = [5, 10],
) -> dict[str, Any]:
    """Compare raw feature SHAP fold stability against cluster- and family-grouped SHAP."""
    raw_imp = [np.mean(np.abs(m), axis=0) for m in fold_shap_matrices]
    raw_stats = compute_fold_ranking_stability(raw_imp, bundle.feature_names, top_k_list)

    cluster_map = cluster_collinear_features(bundle, distance_threshold=distance_threshold)
    cluster_imp: list[np.ndarray] = []
    cluster_names: list[str] = []
    for m in fold_shap_matrices:
        gm, cluster_names = aggregate_shap_by_groups(m, bundle.feature_names, cluster_map)
        cluster_imp.append(np.mean(np.abs(gm), axis=0))
    cluster_stats = compute_fold_ranking_stability(cluster_imp, cluster_names, [3, 5])

    phys_map = build_physiological_groups(bundle)
    phys_imp: list[np.ndarray] = []
    phys_names: list[str] = []
    for m in fold_shap_matrices:
        gm, phys_names = aggregate_shap_by_groups(m, bundle.feature_names, phys_map)
        phys_imp.append(np.mean(np.abs(gm), axis=0))
    phys_stats = compute_fold_ranking_stability(phys_imp, phys_names, [3, 5])

    return {
        "raw_features": raw_stats,
        "correlation_clusters": {
            "cluster_definitions": cluster_map,
            **cluster_stats,
        },
        "physiological_families": {
            "family_counts": {k: len(v) for k, v in phys_map.items()},
            **phys_stats,
        },
    }
