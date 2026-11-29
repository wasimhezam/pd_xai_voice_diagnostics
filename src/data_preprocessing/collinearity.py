"""Multicollinearity audit and hierarchical feature clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing.datasets import DatasetBundle


def compute_spearman_summary(
    bundle: DatasetBundle, threshold: float = 0.90, compute_vif: bool = False
) -> dict[str, object]:
    """Summarize pairwise |Spearman rho| >= threshold and optional VIF diagnostics."""
    corr = bundle.X.corr(method="spearman").abs().fillna(0.0)
    vals = corr.to_numpy()
    upper_i, upper_j = np.triu_indices_from(vals, k=1)
    mask = vals[upper_i, upper_j] >= threshold
    pairs = [
        (
            bundle.feature_names[int(i)],
            bundle.feature_names[int(j)],
            float(vals[int(i), int(j)]),
        )
        for i, j in zip(upper_i[mask], upper_j[mask])
    ]
    pairs.sort(key=lambda item: item[2], reverse=True)

    summary: dict[str, object] = {
        "n_features": len(bundle.feature_names),
        "threshold": threshold,
        "n_pairs_ge_threshold": len(pairs),
        "top_collinear_pairs": pairs[:12],
    }

    if compute_vif:
        X_scaled = StandardScaler().fit_transform(bundle.X.to_numpy(dtype=float))
        vifs: list[tuple[str, float]] = []
        for idx, name in enumerate(bundle.feature_names):
            other = np.delete(X_scaled, idx, axis=1)
            beta, *_ = np.linalg.lstsq(other, X_scaled[:, idx], rcond=None)
            pred = other @ beta
            ss_res = float(np.sum((X_scaled[:, idx] - pred) ** 2))
            ss_tot = float(np.sum((X_scaled[:, idx] - np.mean(X_scaled[:, idx])) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            vifs.append((name, float(1.0 / max(1.0 - r2, 1e-9))))
        vifs.sort(key=lambda item: item[1], reverse=True)
        summary["n_features_vif_gt_10"] = sum(v > 10.0 for _, v in vifs)
        summary["vifs"] = vifs

    return summary


def cluster_collinear_features(
    bundle: DatasetBundle, distance_threshold: float = 0.25
) -> dict[str, list[str]]:
    """Group strongly correlated features using complete-linkage on 1 - |rho|."""
    corr = bundle.X.corr(method="spearman").abs().fillna(0.0).to_numpy().copy()
    np.fill_diagonal(corr, 1.0)
    dist = np.clip(1.0 - corr, 0.0, 1.0)
    dist = 0.5 * (dist + dist.T)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="complete")
    labels = fcluster(Z, t=distance_threshold, criterion="distance")

    clusters: dict[int, list[str]] = {}
    for feat, cid in zip(bundle.feature_names, labels):
        clusters.setdefault(int(cid), []).append(feat)

    named: dict[str, list[str]] = {}
    for idx, (_, members) in enumerate(
        sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[1][0])), 1
    ):
        label = (
            members[0]
            if len(members) == 1
            else f"Cluster_{idx:02d}_{members[0]}_plus_{len(members) - 1}"
        )
        named[label] = members
    return named
