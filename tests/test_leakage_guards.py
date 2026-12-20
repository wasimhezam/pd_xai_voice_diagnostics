"""Automated pytest suite verifying leakage guards and dataset integrity."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_preprocessing.collinearity import cluster_collinear_features
from src.data_preprocessing.datasets import (
    OXFORD_FAMILIES,
    harmonize_shared_features,
    load_oxford,
    load_sakar,
    verify_dataset_checksums,
)


def test_raw_dataset_checksums_and_schemas() -> None:
    """Verify exact SHA-256 digests, zero NaNs, and subject counts."""
    checks = verify_dataset_checksums(REPO_ROOT)
    assert checks == {"oxford": True, "sakar": True}

    ox = load_oxford(REPO_ROOT)
    assert ox.X.shape == (195, 22)
    assert not ox.X.isna().any().any()
    assert len(np.unique(ox.groups)) == 32
    assert set(ox.feature_names) == set(OXFORD_FAMILIES)

    sk = load_sakar(REPO_ROOT)
    assert sk.X.shape == (756, 753)
    assert not sk.X.isna().any().any()
    assert len(np.unique(sk.groups)) == 252


def test_harmonized_16_features_align_cleanly() -> None:
    """Ensure harmonized Oxford and Sakar bundles have identical ordered columns."""
    ox16, sk16, meta = harmonize_shared_features(REPO_ROOT)
    assert ox16.X.shape == (195, 16)
    assert sk16.X.shape == (756, 16)
    assert ox16.feature_names == sk16.feature_names
    assert len(meta) == 16


def test_stratified_group_kfold_has_zero_subject_overlap() -> None:
    """Confirm no subject ID appears in both train and test folds."""
    for bundle in (load_oxford(REPO_ROOT), load_sakar(REPO_ROOT)):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        seen_test = []
        for train_idx, test_idx in splitter.split(bundle.X, bundle.y, bundle.groups):
            train_subjects = set(bundle.groups[train_idx])
            test_subjects = set(bundle.groups[test_idx])
            assert train_subjects.isdisjoint(test_subjects)
            assert len(np.unique(bundle.y[test_idx])) == 2
            seen_test.extend(test_idx.tolist())
        assert sorted(seen_test) == list(range(len(bundle.y)))


def test_infold_preprocessing_is_invariant_to_test_outliers() -> None:
    """Verify train-only scaler/fit parameters do not depend on held-out test values."""
    ox = load_oxford(REPO_ROOT)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(splitter.split(ox.X, ox.y, ox.groups))

    X_arr = ox.X.to_numpy(dtype=float)
    X_corrupted = X_arr.copy()
    X_corrupted[test_idx] += 1e6

    scaler_a = StandardScaler().fit(X_arr[train_idx])
    scaler_b = StandardScaler().fit(X_corrupted[train_idx])
    assert np.allclose(scaler_a.mean_, scaler_b.mean_)
    assert np.allclose(scaler_a.scale_, scaler_b.scale_)

    clf_a = clone(LogisticRegression(max_iter=1000)).fit(
        scaler_a.transform(X_arr[train_idx]), ox.y[train_idx]
    )
    clf_b = clone(LogisticRegression(max_iter=1000)).fit(
        scaler_b.transform(X_corrupted[train_idx]), ox.y[train_idx]
    )
    assert np.allclose(clf_a.coef_, clf_b.coef_)


def test_collinear_clustering_covers_all_oxford_features() -> None:
    """Check that correlation clustering partitions all 22 Oxford features cleanly."""
    ox = load_oxford(REPO_ROOT)
    clusters = cluster_collinear_features(ox, distance_threshold=0.25)
    flattened = [f for members in clusters.values() for f in members]
    assert sorted(flattened) == sorted(ox.feature_names)
    assert len(clusters) < len(ox.feature_names)


def test_sakar_acoustics_only_drops_gender() -> None:
    """Confirm Sakar acoustics-only ablation drops gender without modifying group IDs."""
    sk_full = load_sakar(REPO_ROOT, drop_gender=False)
    sk_ac = load_sakar(REPO_ROOT, drop_gender=True)
    assert "gender" in sk_full.feature_names
    assert "gender" not in sk_ac.feature_names
    assert sk_ac.X.shape == (756, 752)
    assert np.array_equal(sk_full.groups, sk_ac.groups)
    assert np.array_equal(sk_full.y, sk_ac.y)
