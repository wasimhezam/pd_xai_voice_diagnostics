"""Unit tests for statistical helpers, grouped Shapley additivity, and XAI metrics."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_preprocessing.datasets import load_oxford
from src.models.benchmark import (
    _fast_balanced_accuracy,
    _fast_binary_pr_auc,
    _fast_binary_roc_auc,
    compute_ece,
    compute_metrics,
    select_youden_threshold,
)
from src.utils.plotting import _save_figure
from src.utils.statistics import (
    holm_bonferroni,
    paired_difference_summary,
    subject_stratified_bootstrap_ci,
)
from src.xai_analysis.explainers import extract_positive_shap
from src.xai_analysis.grouped_shap import (
    aggregate_shap_by_groups,
    build_physiological_groups,
)
from src.xai_analysis.stability_faithfulness import (
    compute_deletion_faithfulness,
    compute_grouped_deletion_faithfulness,
    compute_insertion_faithfulness,
    compute_randomization_sanity_check,
)


def test_grouped_shap_preserves_total_attribution_sum() -> None:
    """Verify Shapley additivity: summing over disjoint groups equals total attribution sum."""
    ox = load_oxford(REPO_ROOT)
    X_s = StandardScaler().fit_transform(ox.X.to_numpy(dtype=float))
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_s, ox.y)
    sv = extract_positive_shap(clf, X_s, X_s[:25], seed=42)
    groups = build_physiological_groups(ox)
    grouped_sv, _ = aggregate_shap_by_groups(sv, ox.feature_names, groups)
    assert np.allclose(np.sum(sv, axis=1), np.sum(grouped_sv, axis=1))


def test_deletion_faithfulness_returns_monotonic_step_grid() -> None:
    """Check deletion faithfulness output schema and step-0 identity."""
    ox = load_oxford(REPO_ROOT)
    X_s = StandardScaler().fit_transform(ox.X.to_numpy(dtype=float))
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_s, ox.y)
    sv = extract_positive_shap(clf, X_s, X_s[:30], seed=42)
    res = compute_deletion_faithfulness(clf, X_s[:30], sv, max_steps=6, seed=42)
    assert res["steps"] == [0, 1, 2, 3, 4, 5, 6]
    assert res["attribution_prob_drop"][0] == 0.0
    assert res["aopc_excess_over_random"] > 0.0


def test_holm_bonferroni_is_monotone_and_bounded() -> None:
    """Verify Holm adjustment preserves bounds [0, 1] and weak ordering."""
    raw = [0.001, 0.04, 0.02, 0.25]
    adj = holm_bonferroni(raw)
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert adj[0] == 0.004
    assert adj[2] == 0.06
    assert adj[1] == 0.08
    assert adj[3] == 0.25

    stats_res = paired_difference_summary([0.9, 0.91, 0.89, 0.92, 0.90], [0.7, 0.72, 0.71, 0.69, 0.70])
    assert stats_res["mean_diff"] > 0.19
    assert stats_res["p_value"] < 0.001


def test_ece_and_youden_threshold_bounds() -> None:
    """Validate ECE calibration bounds and OOF Youden threshold selection."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85, 0.95])
    metrics = compute_metrics(y_true, y_prob, threshold=0.5)
    assert 0.0 <= metrics["ece"] <= 1.0
    assert abs(compute_ece(np.array([0, 1]), np.array([0.0, 1.0])) - 0.0) < 1e-12
    thr = select_youden_threshold(y_true, y_prob)
    assert 0.35 <= thr <= 0.65


def test_insertion_grouped_faithfulness_and_randomization_sanity() -> None:
    """Verify positive insertion/group AOPC and Adebayo randomization collapse."""
    ox = load_oxford(REPO_ROOT)
    X_s = StandardScaler().fit_transform(ox.X.to_numpy(dtype=float))
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_s, ox.y)
    sv = extract_positive_shap(clf, X_s, X_s[:30], seed=42)

    ins = compute_insertion_faithfulness(clf, X_s[:30], sv, max_steps=6, seed=42)
    assert ins["steps"] == [0, 1, 2, 3, 4, 5, 6]
    assert ins["attribution_prob_gain"][0] == 0.0
    assert ins["aopc_insertion_excess"] > 0.0

    groups = build_physiological_groups(ox)
    grp = compute_grouped_deletion_faithfulness(
        clf, X_s[:30], sv, ox.feature_names, groups, seed=42
    )
    assert grp["n_groups"] == len(groups)
    assert grp["group_aopc_excess"] > 0.0

    sanity = compute_randomization_sanity_check(
        LogisticRegression(max_iter=1000, random_state=42),
        X_s,
        ox.y,
        X_s[:30],
        clf,
        sv,
        max_steps=6,
        seed=42,
    )
    assert sanity["trained_aopc_excess"] > sanity["randomized_shap_on_trained_aopc_excess"] + 0.05
    assert abs(sanity["importance_spearman_trained_vs_random"]) < 0.70


def test_fast_binary_metrics_match_sklearn_with_ties() -> None:
    """Ensure fast ROC-AUC and PR-AUC helpers match scikit-learn including tied probabilities."""
    y_true = np.array([1, 1, 1, 0, 0, 1, 0, 0, 1, 0], dtype=int)
    y_prob = np.array([0.9, 0.7, 0.7, 0.4, 0.7, 0.85, 0.4, 0.2, 0.5, 0.1], dtype=float)
    assert abs(_fast_binary_roc_auc(y_true, y_prob) - roc_auc_score(y_true, y_prob)) < 1e-12
    assert abs(_fast_binary_pr_auc(y_true, y_prob) - average_precision_score(y_true, y_prob)) < 1e-12
    assert abs(_fast_balanced_accuracy(y_true, y_prob, 0.5) - compute_metrics(y_true, y_prob, 0.5)["balanced_accuracy"]) < 1e-12


def test_subject_stratified_bootstrap_ci_bounds_and_stratification() -> None:
    """Verify subject-stratified bootstrap preserves both classes and produces valid CIs."""
    y_true = np.array([1] * 24 + [0] * 8, dtype=int)
    rng = np.random.default_rng(7)
    y_prob = np.clip(np.where(y_true == 1, rng.normal(0.75, 0.15, 32), rng.normal(0.35, 0.15, 32)), 0.01, 0.99)
    obs_auc = _fast_binary_roc_auc(y_true, y_prob)

    cis = subject_stratified_bootstrap_ci(
        y_true,
        y_prob,
        metric_fns={
            "roc_auc": _fast_binary_roc_auc,
            "class_balance_sum": lambda yt, yp: float(np.sum(yt)),
        },
        n_boot=200,
        seed=42,
    )
    lo_auc, hi_auc = cis["roc_auc"]
    assert 0.0 <= lo_auc <= obs_auc <= hi_auc <= 1.0
    assert np.isfinite(lo_auc) and np.isfinite(hi_auc)
    # Stratified resampling must maintain exactly 24 positives on every draw.
    assert cis["class_balance_sum"] == (24.0, 24.0)


def test_save_figure_writes_raster_and_vectors(tmp_path: Path) -> None:
    """Verify _save_figure generates high-DPI PNG plus PDF and SVG vector copies."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    out_png = tmp_path / "sample_fig.png"
    _save_figure(fig, out_png)

    assert out_png.exists() and out_png.stat().st_size > 0
    pdf_path = tmp_path / "vector" / "sample_fig.pdf"
    svg_path = tmp_path / "vector" / "sample_fig.svg"
    assert pdf_path.exists() and pdf_path.read_bytes().startswith(b"%PDF-")
    assert svg_path.exists() and "<svg" in svg_path.read_text(encoding="utf-8")
