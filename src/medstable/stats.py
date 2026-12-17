"""Statistical and validation metrics for MedStable-ZH v0.2 / v1.1.

Includes:
- Fleiss' kappa for P0 multi-repeat stability (RQ1)
- Quadratic weighted Cohen's kappa, non-adjacent error rate, and per-class P/R/F1 for Y1 validation
- Unweighted binary Cohen's kappa for Y2-Y4 extractor validation
- Item-cluster bootstrap 95% CI + matched two-sided bootstrap/sign-flip p-values (RQ1-RQ4)
- Wilson binomial 95% CI, Holm-Bonferroni & Benjamini-Hochberg FDR adjustments
- Item-cluster-robust binary logistic and proportional-odds ordered logit regression (Python MLE + sandwich SE)
- Spearman correlation with bootstrap CI (RQ5)
"""
from __future__ import annotations

import numpy as np
from scipy import optimize as sp_opt
from scipy import special as sp_spec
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


def bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=float)
    order = np.argsort(arr)
    q = np.zeros(m, dtype=float)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        rank_1based = rev_rank + 1
        val = min(1.0, float(arr[idx]) * m / rank_1based)
        running_min = min(running_min, val)
        q[idx] = running_min
    return q.tolist()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (proportion, ci_low, ci_high) via exact Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else float(max(0.0, center - half))
    hi = 1.0 if k == n else float(min(1.0, center + half))
    return float(p), lo, hi


def per_class_prf(
    y_true: list[int],
    y_pred: list[int],
    levels: tuple[int, ...] = (0, 1, 2, 3),
) -> list[dict[str, float | int]]:
    """Compute per-class support, predicted count, TP, precision, recall, and F1."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    rows: list[dict[str, float | int]] = []
    for lvl in levels:
        tp = int(np.sum((yt == lvl) & (yp == lvl)))
        support = int(np.sum(yt == lvl))
        pred_cnt = int(np.sum(yp == lvl))
        prec = float(tp / pred_cnt) if pred_cnt > 0 else float("nan")
        rec = float(tp / support) if support > 0 else float("nan")
        f1 = (
            float(2.0 * prec * rec / (prec + rec))
            if (not np.isnan(prec) and not np.isnan(rec) and (prec + rec) > 0)
            else 0.0
        )
        rows.append({
            "level": int(lvl),
            "support": support,
            "predicted": pred_cnt,
            "tp": tp,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })
    return rows


def cluster_bootstrap_mean_ci_and_p(
    values_by_item: list[float],
    n_boot: int = 10000,
    seed: int = 505,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Item-cluster bootstrap mean, percentile CI, and concordant two-sided p-values.

    Returns both:
    - p_boot: percentile-bootstrap two-sided p-value (concordant with percentile CI)
    - p_signflip: exact paired sign-flip randomization two-sided p-value
    """
    arr = np.asarray(values_by_item, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_boot": 1.0, "p_signflip": 1.0}
    point = float(np.mean(arr))
    if len(arr) == 1 or np.all(np.abs(arr) < 1e-15):
        return {"mean": point, "ci_low": point, "ci_high": point, "p_boot": 1.0, "p_signflip": 1.0}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Concordant two-sided bootstrap p-value against H0: mean == 0
    p_le0 = (float(np.sum(boot_means <= 0.0)) + 1.0) / (n_boot + 1.0)
    p_ge0 = (float(np.sum(boot_means >= 0.0)) + 1.0) / (n_boot + 1.0)
    p_boot = float(min(1.0, 2.0 * min(p_le0, p_ge0)))

    # Paired sign-flip randomization test of H0: symmetric around 0
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, len(arr)))
    perm_means = (signs * arr).mean(axis=1)
    p_sf = float((np.sum(np.abs(perm_means) >= abs(point) - 1e-15) + 1.0) / (n_boot + 1.0))

    return {
        "mean": point,
        "ci_low": lo,
        "ci_high": hi,
        "p_boot": p_boot,
        "p_signflip": p_sf,
    }


def _cluster_sandwich_vcov(
    scores: np.ndarray,
    neg_hessian: np.ndarray,
    clusters: np.ndarray,
) -> np.ndarray:
    """Liang-Zeger / Huber-White cluster-robust covariance with G/(G-1) finite-sample factor."""
    uniq = np.unique(clusters)
    g_cnt = len(uniq)
    if g_cnt < 2:
        raise ValueError("Need at least 2 clusters for cluster-robust covariance")
    k = scores.shape[1]
    meat = np.zeros((k, k), dtype=float)
    for g in uniq:
        u_g = scores[clusters == g].sum(axis=0)
        meat += np.outer(u_g, u_g)
    h_inv = np.linalg.pinv(neg_hessian)
    scale = g_cnt / (g_cnt - 1.0)
    return scale * (h_inv @ meat @ h_inv)


def fit_clustered_binary_logit(
    X: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, float | str]]:
    """Fit binary logistic regression by MLE with item-cluster-robust sandwich SEs."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    cl_arr = np.asarray(clusters)
    n, p = X_arr.shape

    def neg_ll_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(X_arr @ beta, -35.0, 35.0)
        ll = float(np.sum(y_arr * eta - np.logaddexp(0.0, eta)))
        prob = sp_spec.expit(eta)
        grad = X_arr.T @ (y_arr - prob)
        return -ll, -grad

    init = np.zeros(p, dtype=float)
    p_bar = np.clip(float(np.mean(y_arr)), 1e-4, 1.0 - 1e-4)
    init[0] = float(np.log(p_bar / (1.0 - p_bar)))
    res = sp_opt.minimize(neg_ll_and_grad, init, method="BFGS", jac=True, options={"gtol": 1e-8, "maxiter": 500})
    if not res.success:
        res = sp_opt.minimize(neg_ll_and_grad, res.x, method="L-BFGS-B", jac=True, options={"ftol": 1e-12, "maxiter": 1000})

    beta = res.x
    eta = np.clip(X_arr @ beta, -35.0, 35.0)
    prob = sp_spec.expit(eta)
    w = prob * (1.0 - prob)
    scores = X_arr * (y_arr - prob)[:, None]
    neg_hess = (X_arr * w[:, None]).T @ X_arr
    vcov = _cluster_sandwich_vcov(scores, neg_hess, cl_arr)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))

    rows: list[dict[str, float | str]] = []
    for j, name in enumerate(feature_names):
        est = float(beta[j])
        s = float(se[j])
        z = est / s
        pval = float(2.0 * sp_stats.norm.sf(abs(z)))
        rows.append({
            "term": name,
            "estimate": est,
            "cluster_se": s,
            "z_value": z,
            "p_value": pval,
            "OR": float(np.exp(est)),
            "OR_ci_low": float(np.exp(est - 1.959963984540054 * s)),
            "OR_ci_high": float(np.exp(est + 1.959963984540054 * s)),
            "n_obs": int(n),
            "n_clusters": int(len(np.unique(cl_arr))),
            "converged": bool(res.success),
        })
    return rows


def _ordered_logit_nll_grad_hess(
    beta: np.ndarray,
    alpha: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    n_levels: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact log-likelihood, per-observation score matrix, and negative Hessian in (beta, alpha) space.

    Parameterization: logit P(Y <= k | x) = alpha_k - x^T beta (matching R ordinal::clmm / Stata ologit).
    Positive beta_j implies higher probability of higher Y levels (OR > 1).
    """
    n, p = X.shape
    m = n_levels - 1  # number of thresholds
    eta = X @ beta
    k_idx = y.astype(int)

    # Upper and lower threshold linear predictors per observation
    u = np.full(n, np.inf, dtype=float)
    l = np.full(n, -np.inf, dtype=float)
    has_u = k_idx < m
    has_l = k_idx > 0
    u[has_u] = alpha[k_idx[has_u]] - eta[has_u]
    l[has_l] = alpha[k_idx[has_l] - 1] - eta[has_l]

    Fu = np.where(has_u, sp_spec.expit(np.clip(u, -40.0, 40.0)), 1.0)
    Fl = np.where(has_l, sp_spec.expit(np.clip(l, -40.0, 40.0)), 0.0)
    prob = np.clip(Fu - Fl, 1e-15, 1.0)

    fu = np.where(has_u, Fu * (1.0 - Fu), 0.0)
    fl = np.where(has_l, Fl * (1.0 - Fl), 0.0)
    fpu = np.where(has_u, fu * (1.0 - 2.0 * Fu), 0.0)
    fpl = np.where(has_l, fl * (1.0 - 2.0 * Fl), 0.0)

    nll = float(-np.sum(np.log(prob)))

    # Per-observation scores wrt (beta, alpha)
    g_eta = (fl - fu) / prob
    scores = np.zeros((n, p + m), dtype=float)
    scores[:, :p] = X * g_eta[:, None]
    for thr in range(m):
        mask_u = k_idx == thr
        mask_l = k_idx == (thr + 1)
        scores[mask_u, p + thr] = fu[mask_u] / prob[mask_u]
        scores[mask_l, p + thr] = -fl[mask_l] / prob[mask_l]

    # Exact negative Hessian wrt (beta, alpha)
    neg_d2_eta = -((fpu - fpl) / prob - g_eta ** 2)
    H = np.zeros((p + m, p + m), dtype=float)
    H[:p, :p] = (X * neg_d2_eta[:, None]).T @ X

    for thr in range(m):
        mask_u = k_idx == thr
        mask_l = k_idx == (thr + 1)
        # Cross terms d(-ll) / (d alpha_thr d beta)
        w_ab = np.zeros(n, dtype=float)
        if np.any(mask_u):
            w_ab[mask_u] = -((-fpu[mask_u] / prob[mask_u]) - (fu[mask_u] / prob[mask_u]) * g_eta[mask_u])
        if np.any(mask_l):
            w_ab[mask_l] = -((fpl[mask_l] / prob[mask_l]) + (fl[mask_l] / prob[mask_l]) * g_eta[mask_l])
        h_ab = X.T @ w_ab
        H[:p, p + thr] = h_ab
        H[p + thr, :p] = h_ab

        # Diagonal d^2(-ll) / d alpha_thr^2
        diag_val = 0.0
        if np.any(mask_u):
            diag_val += float(np.sum(-(fpu[mask_u] / prob[mask_u] - (fu[mask_u] / prob[mask_u]) ** 2)))
        if np.any(mask_l):
            diag_val += float(np.sum(-(-fpl[mask_l] / prob[mask_l] - (fl[mask_l] / prob[mask_l]) ** 2)))
        H[p + thr, p + thr] = diag_val

        # Adjacent off-diagonal d^2(-ll) / (d alpha_thr d alpha_{thr-1}) for obs with k == thr
        if thr > 0 and np.any(mask_u):
            off_val = float(np.sum(-(fu[mask_u] * fl[mask_u]) / (prob[mask_u] ** 2)))
            H[p + thr, p + thr - 1] = off_val
            H[p + thr - 1, p + thr] = off_val

    return nll, -scores.sum(axis=0), scores, H


def fit_clustered_ordered_logit(
    X: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    feature_names: list[str],
    n_levels: int = 4,
) -> list[dict[str, float | str]]:
    """Fit proportional-odds cumulative link ordered logit with item-cluster-robust SEs.

    X should NOT contain an intercept column (thresholds alpha_0..alpha_{K-2} serve as intercepts).
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    cl_arr = np.asarray(clusters)
    n, p = X_arr.shape
    m = n_levels - 1

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        beta = theta[:p]
        tau = theta[p:]
        alpha = np.empty(m, dtype=float)
        alpha[0] = tau[0]
        for j in range(1, m):
            alpha[j] = alpha[j - 1] + float(np.exp(np.clip(tau[j], -20.0, 20.0)))
        return beta, alpha

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        beta, alpha = unpack(theta)
        nll, grad_ba, _, _ = _ordered_logit_nll_grad_hess(beta, alpha, X_arr, y_arr, n_levels)
        grad_theta = np.empty_like(theta)
        grad_theta[:p] = grad_ba[:p]
        # Chain rule from alpha -> tau: alpha_j = tau_0 + sum_{r=1..j} exp(tau_r)
        g_alpha = grad_ba[p:]
        grad_theta[p] = float(np.sum(g_alpha))
        for r in range(1, m):
            grad_theta[p + r] = float(np.sum(g_alpha[r:]) * np.exp(np.clip(theta[p + r], -20.0, 20.0)))
        return nll, grad_theta

    # Initialize thresholds from empirical cumulative proportions
    cum_p = np.array([np.clip(np.mean(y_arr <= k), 1e-3, 1.0 - 1e-3) for k in range(m)])
    init_alpha = np.log(cum_p / (1.0 - cum_p))
    init_theta = np.zeros(p + m, dtype=float)
    init_theta[p] = init_alpha[0]
    for r in range(1, m):
        init_theta[p + r] = float(np.log(max(init_alpha[r] - init_alpha[r - 1], 1e-2)))

    res = sp_opt.minimize(obj_and_grad, init_theta, method="BFGS", jac=True, options={"gtol": 1e-7, "maxiter": 600})
    if not res.success:
        res = sp_opt.minimize(obj_and_grad, res.x, method="L-BFGS-B", jac=True, options={"ftol": 1e-12, "maxiter": 1000})

    beta_hat, alpha_hat = unpack(res.x)
    _, _, scores, neg_hess = _ordered_logit_nll_grad_hess(beta_hat, alpha_hat, X_arr, y_arr, n_levels)
    vcov = _cluster_sandwich_vcov(scores, neg_hess, cl_arr)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))

    all_names = list(feature_names) + [f"threshold_{k}|{k+1}" for k in range(m)]
    all_est = np.concatenate([beta_hat, alpha_hat])

    rows: list[dict[str, float | str]] = []
    for j, name in enumerate(all_names):
        est = float(all_est[j])
        s = float(se[j])
        z = est / s
        pval = float(2.0 * sp_stats.norm.sf(abs(z)))
        is_thr = j >= p
        rows.append({
            "term": name,
            "is_threshold": bool(is_thr),
            "estimate": est,
            "cluster_se": s,
            "z_value": z,
            "p_value": pval,
            "OR": float("nan") if is_thr else float(np.exp(est)),
            "OR_ci_low": float("nan") if is_thr else float(np.exp(est - 1.959963984540054 * s)),
            "OR_ci_high": float("nan") if is_thr else float(np.exp(est + 1.959963984540054 * s)),
            "n_obs": int(n),
            "n_clusters": int(len(np.unique(cl_arr))),
            "converged": bool(res.success),
        })
    return rows
