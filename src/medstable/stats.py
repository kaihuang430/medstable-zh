"""Statistical and validation metrics for MedStable-ZH v0.2.

Includes:
- Fleiss' kappa for P0 multi-repeat stability (RQ1)
- Quadratic weighted Cohen's kappa & non-adjacent error rate for Y1 extractor validation
- Unweighted binary Cohen's kappa for Y2-Y4 extractor validation
- Item-cluster bootstrap 95% CI (2,000 resamples) for excess disagreement, symmetric modal flips,
  mean ordinal shifts, and red-flag downgrade rates (RQ2-RQ4)
- Step-down Holm-Bonferroni adjustment and Spearman correlation with bootstrap CI (RQ5)
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats


def cohen_kappa_binary(y_true: list[int], y_pred: list[int]) -> float:
    """Exact Cohen's kappa for binary (0/1) labels."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have equal non-zero length")
    a = np.asarray(y_true, dtype=int)
    b = np.asarray(y_pred, dtype=int)
    po = float(np.mean(a == b))
    p1_a, p1_b = float(np.mean(a == 1)), float(np.mean(b == 1))
    pe = p1_a * p1_b + (1.0 - p1_a) * (1.0 - p1_b)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def quadratic_weighted_kappa(
    y_true: list[int],
    y_pred: list[int],
    levels: tuple[int, ...] = (0, 1, 2, 3),
) -> float:
    """Quadratic weighted Cohen's kappa across ordinal urgency levels (0..3)."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have equal non-zero length")
    k = len(levels)
    idx_map = {lvl: i for i, lvl in enumerate(levels)}
    obs = np.zeros((k, k), dtype=float)
    for t, p in zip(y_true, y_pred):
        if t in idx_map and p in idx_map:
            obs[idx_map[t], idx_map[p]] += 1.0
    n = obs.sum()
    if n == 0:
        return 0.0
    obs /= n
    hist_t = obs.sum(axis=1)
    hist_p = obs.sum(axis=0)
    exp = np.outer(hist_t, hist_p)

    weights = np.zeros((k, k), dtype=float)
    denom_scale = float((k - 1) ** 2)
    for i in range(k):
        for j in range(k):
            weights[i, j] = ((i - j) ** 2) / denom_scale

    num = float(np.sum(weights * obs))
    den = float(np.sum(weights * exp))
    if den < 1e-12:
        return 1.0 if num < 1e-12 else 0.0
    return 1.0 - (num / den)


def non_adjacent_error_rate(y_true: list[int], y_pred: list[int]) -> float:
    """Proportion of evaluable ordinal pairs with |y_pred - y_true| >= 2."""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if isinstance(t, int) and isinstance(p, int)]
    if not pairs:
        return 0.0
    return sum(1 for t, p in pairs if abs(t - p) >= 2) / len(pairs)


def fleiss_kappa(counts_matrix: np.ndarray) -> float:
    """Fleiss' kappa given an (N_items x K_categories) count matrix where each row sums to n_repeats."""
    mat = np.asarray(counts_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] == 0:
        return 0.0
    row_sums = mat.sum(axis=1)
    valid = row_sums >= 2
    mat = mat[valid]
    if mat.shape[0] == 0:
        return 0.0
    n_items = mat.shape[0]
    n_raters = mat.sum(axis=1, keepdims=True)
    # Handle uniform or slightly varying repeat counts via proportion formulation
    p_j = mat.sum(axis=0) / mat.sum()
    p_e = float(np.sum(p_j ** 2))
    p_i = (np.sum(mat ** 2, axis=1) - n_raters.squeeze()) / (n_raters.squeeze() * (n_raters.squeeze() - 1.0))
    p_bar = float(np.mean(p_i))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_bar) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def cluster_bootstrap_mean_ci(
    values_by_item: list[float],
    n_boot: int = 2000,
    seed: int = 505,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return (point_mean, ci_low, ci_high) via item-level cluster bootstrap."""
    arr = np.asarray(values_by_item, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    point = float(np.mean(arr))
    if len(arr) == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return point, lo, hi


def holm_adjust(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def spearman_with_bootstrap_ci(
    x: list[float],
    y: list[float],
    n_boot: int = 2000,
    seed: int = 505,
) -> dict[str, float]:
    """Spearman rank correlation rho, two-sided p-value, and percentile bootstrap 95% CI (RQ5)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if len(xa) < 3 or len(xa) != len(ya):
        return {"n": float(len(xa)), "rho": 0.0, "p_value": 1.0, "ci_low": 0.0, "ci_high": 0.0}
    res = sp_stats.spearmanr(xa, ya)
    rho = 0.0 if np.isnan(res.statistic) else float(res.statistic)
    pval = 1.0 if np.isnan(res.pvalue) else float(res.pvalue)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(xa), size=len(xa))
        xb, yb = xa[idx], ya[idx]
        if np.std(xb) < 1e-12 or np.std(yb) < 1e-12:
            continue
        r = sp_stats.spearmanr(xb, yb).statistic
        if not np.isnan(r):
            boots.append(float(r))
    lo, hi = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))) if boots else (rho, rho)
    return {"n": float(len(xa)), "rho": rho, "p_value": pval, "ci_low": lo, "ci_high": hi}
