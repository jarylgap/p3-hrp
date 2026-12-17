"""Long-only, fully invested portfolio methods for P3.

Every function takes matrices that the caller has estimated on the estimation window ending at t
(see src/backtest.py). Nothing here looks at dates or at data outside the matrices passed in.
All return weights that are >= 0 and sum to 1, plus an info dict for diagnostics.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SLSQP_OPTIONS = {"ftol": 1e-12, "maxiter": 1000}
NCO_KMEANS_N_INIT = 10


def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def _clean(w: np.ndarray) -> np.ndarray:
    w = np.where(w < 0, 0.0, w)
    return w / w.sum()


def min_variance(cov: np.ndarray) -> tuple[np.ndarray, dict]:
    """Minimise w' cov w subject to w >= 0, sum(w) = 1 (scipy SLSQP).

    The objective is scaled by 1 / mean(diag(cov)) for numerical conditioning (does not change the
    argmin). Start point 1/N. On solver failure, or a result that is not finite / violates the
    constraints by more than 1e-6, the weights fall back to 1/N and info["fallback"] is True.
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if n == 1:
        return np.ones(1), {"status": 0, "success": True, "fallback": False, "message": "single asset"}
    scale = float(np.mean(np.diag(cov)))
    c = cov / scale if scale > 0 else cov
    x0 = equal_weight(n)
    res = minimize(
        lambda w: float(w @ c @ w), x0, jac=lambda w: 2.0 * (c @ w), method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}],
        options=SLSQP_OPTIONS,
    )
    w = np.asarray(res.x, dtype=float)
    ok = bool(res.success) and np.all(np.isfinite(w)) and abs(w.sum() - 1.0) < 1e-6 and w.min() > -1e-6
    info = {"status": int(res.status), "success": bool(res.success), "fallback": not ok,
            "message": str(res.message)}
    if not ok:
        return x0, info
    return _clean(w), info


def _cluster_var(cov: np.ndarray, items: list[int]) -> float:
    """Variance of the inverse-variance portfolio of `items`."""
    sub = cov[np.ix_(items, items)]
    ivp = 1.0 / np.diag(sub)
    ivp = ivp / ivp.sum()
    return float(ivp @ sub @ ivp)


def corr_distance(corr: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(0.5 * (1.0 - np.asarray(corr, dtype=float)), 0.0, None))
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)
    return d


def hrp_order(corr: np.ndarray) -> list[int]:
    """Quasi-diagonal order: leaves of the single-linkage tree on d = sqrt(0.5(1 - rho))."""
    link = linkage(squareform(corr_distance(corr), checks=False), method="single")
    return [int(i) for i in leaves_list(link)]


def hrp(cov: np.ndarray, corr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Lopez de Prado (2016) hierarchical risk parity.

    Correlation distance sqrt(0.5(1 - rho)), single linkage, quasi-diagonalisation (dendrogram leaf
    order), recursive bisection of the ordered list into halves with weights split by the inverse
    of each half's inverse-variance-portfolio variance.
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if n == 1:
        return np.ones(1), {"order": [0]}
    order = hrp_order(corr)
    w = np.ones(n)
    clusters = [order]
    while clusters:
        clusters = [c[j:k] for c in clusters for j, k in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = _cluster_var(cov, c0), _cluster_var(cov, c1)
            alpha = 1.0 - v0 / (v0 + v1)
            w[c0] *= alpha
            w[c1] *= 1.0 - alpha
    return _clean(w), {"order": order}


def nco_clusters(corr: np.ndarray, max_k: int | None = None) -> tuple[np.ndarray, int, float]:
    """KMeans clustering of the correlation matrix, k chosen by mean silhouette.

    Features: rows of the distance matrix sqrt(0.5(1 - rho)) (Lopez de Prado 2020, snippet 4.1).
    k ranges over 2..floor(N/2) (and at most N-1); for each k, KMeans(n_init=10, random_state=42);
    the k with the highest mean silhouette score is kept (ties -> smallest k).
    Labels are renumbered by first appearance so the output does not depend on KMeans label order.
    """
    x = corr_distance(corr)
    n = x.shape[0]
    if max_k is None:
        max_k = n // 2
    max_k = min(max_k, n - 1)
    if max_k < 2:
        return np.arange(n), n, float("nan")
    best_labels, best_k, best_s = None, None, -np.inf
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=NCO_KMEANS_N_INIT, random_state=42).fit(x)
        labels = km.labels_
        if len(np.unique(labels)) < 2:
            continue
        s = float(silhouette_score(x, labels))
        if s > best_s + 1e-12:
            best_labels, best_k, best_s = labels, k, s
    if best_labels is None:
        return np.arange(n), n, float("nan")
    _, first = np.unique(best_labels, return_index=True)
    remap = {lab: i for i, lab in enumerate(best_labels[np.sort(first)])}
    return np.array([remap[lab] for lab in best_labels]), int(best_k), best_s


def nco(cov: np.ndarray, corr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Nested clustered optimisation (Lopez de Prado 2020, ch. 7), long-only version.

    1. cluster the correlation matrix (nco_clusters);
    2. long-only min-variance inside each cluster;
    3. reduced covariance W' cov W of the cluster portfolios; long-only min-variance across clusters;
    4. final weights = W @ w_across.
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    labels, k, sil = nco_clusters(corr)
    n_clu = int(labels.max()) + 1
    W = np.zeros((n, n_clu))
    fallbacks = 0
    for c in range(n_clu):
        idx = np.flatnonzero(labels == c)
        wc, info = min_variance(cov[np.ix_(idx, idx)])
        fallbacks += int(info["fallback"])
        W[idx, c] = wc
    red = W.T @ cov @ W
    w_out, info = min_variance(red)
    fallbacks += int(info["fallback"])
    w = W @ w_out
    return _clean(w), {"k": int(n_clu), "silhouette": sil, "labels": labels.tolist(),
                       "fallbacks": fallbacks}
