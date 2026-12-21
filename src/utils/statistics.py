"""Inferential statistics, effect sizes, confidence intervals, and Holm correction."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats


def paired_difference_summary(
    a_vals: list[float] | np.ndarray,
    b_vals: list[float] | np.ndarray,
) -> dict[str, float | int | str]:
    """Evaluate paired difference (a - b) with assumption-checked test and Cohen's dz."""
    a_arr = np.asarray(a_vals, dtype=float)
    b_arr = np.asarray(b_vals, dtype=float)
    diff = a_arr - b_arr
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0

    shapiro_p = (
        float(stats.shapiro(diff).pvalue)
        if n >= 3 and sd_d > 1e-12
        else 1.0
    )
    se = sd_d / np.sqrt(n) if n > 0 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci_low = mean_d - t_crit * se
    ci_high = mean_d + t_crit * se
    cohens_dz = mean_d / sd_d if sd_d > 1e-12 else 0.0

    if sd_d <= 1e-12:
        test_name, stat_val, p_val = "degenerate", 0.0, 1.0
    elif shapiro_p >= 0.05:
        res = stats.ttest_rel(a_arr, b_arr)
        test_name, stat_val, p_val = "paired_t", float(res.statistic), float(res.pvalue)
    else:
        res = stats.wilcoxon(a_arr, b_arr)
        test_name, stat_val, p_val = "wilcoxon", float(res.statistic), float(res.pvalue)

    return {
        "n_pairs": int(n),
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "cohens_dz": float(cohens_dz),
        "shapiro_p": shapiro_p,
        "test": test_name,
        "statistic": stat_val,
        "p_value": p_val,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values preserving original ordering."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def subject_stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]],
    n_boot: int = 2000,
    seed: int = 42,
    ci: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """Compute class-stratified subject-level percentile bootstrap confidence intervals.

    Resamples positive and negative subjects independently with replacement so every
    bootstrap replicate preserves exact class counts and avoids single-class collapse.
    """
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must lie in (0, 1), got {ci}")

    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    if len(y_arr) != len(p_arr):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_arr)} vs len(y_prob)={len(p_arr)}")

    pos_idx = np.flatnonzero(y_arr == 1)
    neg_idx = np.flatnonzero(y_arr == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {name: (float("nan"), float("nan")) for name in metric_fns}

    rng = np.random.default_rng(seed)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    pos_draws = rng.choice(pos_idx, size=(n_boot, n_pos), replace=True)
    neg_draws = rng.choice(neg_idx, size=(n_boot, n_neg), replace=True)
    # y_boot is identical across all replicates because draws are class-stratified.
    y_boot = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    p_boot_mat = np.concatenate([p_arr[pos_draws], p_arr[neg_draws]], axis=1)

    alpha_lo = 50.0 * (1.0 - ci)
    alpha_hi = 100.0 - alpha_lo
    samples = {name: np.empty(n_boot, dtype=float) for name in metric_fns}
    for b_idx in range(n_boot):
        p_b = p_boot_mat[b_idx]
        for name, fn in metric_fns.items():
            samples[name][b_idx] = float(fn(y_boot, p_b))

    return {
        name: (
            float(np.percentile(vals, alpha_lo)),
            float(np.percentile(vals, alpha_hi)),
        )
        for name, vals in samples.items()
    }
