"""RMT denoising of a correlation matrix (constant residual eigenvalue method).

Denoising step as in Lopez de Prado, *Machine Learning for Asset Managers* (2020), ch. 2.3:
eigenvalues at or below the Marchenko-Pastur (MP) upper edge lambda_+ are treated as noise and
replaced by their average (trace preserved); the matrix is rebuilt and rescaled to unit diagonal.

MP fit (design choice, see 02_ml-modeler_note.md): the MP law for a correlation matrix of N assets
estimated from T observations (q = T/N) has edge lambda_+ = sigma^2 (1 + sqrt(1/q))^2. The noise
variance sigma^2 is estimated from the eigenvalues of the window's own correlation matrix with the
Laloux-Cizeau-Potters-Bouchaud (2000) moment fit: sigma^2 = 1 - lambda_max / N, i.e. the variance
left after removing the market mode (the mean of the MP law equals sigma^2). The KDE least-squares
fit of Lopez de Prado (2020, snippet 2.4) was designed for N ~ 1000; with N <= 20 eigenvalues it
runs to the upper bound sigma^2 -> 1 on every window, so it is not used.

Everything here is a function of the matrix passed in. The caller passes a correlation matrix
computed only on the estimation window ending at t, and n_obs = T of that window. No randomness.
"""
from __future__ import annotations

import numpy as np


def mp_bounds(sigma2: float, q: float) -> tuple[float, float]:
    """Support [lambda_-, lambda_+] of the Marchenko-Pastur law with variance sigma2, q = T/N."""
    s = np.sqrt(1.0 / q)
    return sigma2 * (1.0 - s) ** 2, sigma2 * (1.0 + s) ** 2


def mp_pdf(sigma2: float, q: float, x: np.ndarray) -> np.ndarray:
    """Marchenko-Pastur density at points x (0 outside the support); used in tests."""
    lo, hi = mp_bounds(sigma2, q)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    inside = (x > lo) & (x < hi)
    xi = x[inside]
    out[inside] = q / (2.0 * np.pi * sigma2 * xi) * np.sqrt((hi - xi) * (xi - lo))
    return out


def fit_mp_sigma2(evals: np.ndarray) -> float:
    """Noise variance of the MP law from the window's eigenvalues: 1 - lambda_max / N, in (0, 1]."""
    evals = np.asarray(evals, dtype=float)
    n = len(evals)
    return float(np.clip(1.0 - evals.max() / n, 1e-6, 1.0))


def denoise_corr(corr: np.ndarray, n_obs: int) -> tuple[np.ndarray, dict]:
    """Constant-residual-eigenvalue denoised correlation matrix.

    corr: N x N correlation matrix estimated on a window of n_obs observations.
    Returns (denoised correlation, info dict with sigma2, lambda_plus, n_facts).
    The largest eigenvalue is always kept as signal (n_facts >= 1).
    """
    corr = np.asarray(corr, dtype=float)
    n = corr.shape[0]
    if n < 2:
        return corr.copy(), {"sigma2": float("nan"), "lambda_plus": float("nan"), "n_facts": n}
    q = n_obs / n
    evals, evecs = np.linalg.eigh(corr)
    order = np.argsort(evals)[::-1]  # descending
    evals, evecs = evals[order], evecs[:, order]
    sigma2 = fit_mp_sigma2(evals)
    lam_plus = mp_bounds(sigma2, q)[1]
    n_facts = int(np.clip((evals > lam_plus).sum(), 1, n))
    new = evals.copy()
    if n_facts < n:
        new[n_facts:] = evals[n_facts:].sum() / (n - n_facts)
    c1 = (evecs * new) @ evecs.T
    d = np.sqrt(np.diag(c1))
    c1 = c1 / np.outer(d, d)
    c1 = 0.5 * (c1 + c1.T)
    np.fill_diagonal(c1, 1.0)
    return c1, {"sigma2": sigma2, "lambda_plus": float(lam_plus), "n_facts": n_facts}
