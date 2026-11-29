"""Inferential statistics, effect sizes, confidence intervals, and Holm correction."""

from __future__ import annotations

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
