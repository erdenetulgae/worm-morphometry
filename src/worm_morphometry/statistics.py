"""Statistical helpers with explicit seeds and no module-level RNG."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
from scipy import stats


def kruskal(groups: Sequence[Sequence[float] | np.ndarray]) -> tuple[float, float]:
    """Run a Kruskal-Wallis H-test across groups and return (H, p)."""
    arrays = [np.asarray(g, dtype=np.float64) for g in groups]
    h_stat, p_val = stats.kruskal(*arrays)
    return float(h_stat), float(p_val)


def mannwhitney(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> tuple[float, float]:
    """Run a two-sided Mann-Whitney U test and return (U, p)."""
    u_stat, p_val = stats.mannwhitneyu(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        alternative="two-sided",
    )
    return float(u_stat), float(p_val)


def holm(pvalues: Iterable[float]) -> np.ndarray:
    """Return Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(list(pvalues), dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, float(p[idx]) * (m - rank)))
        adjusted[idx] = running_max
    return adjusted


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    stat: Callable[[np.ndarray], float],
    n: int = 5000,
    seed: int | None = None,
    *,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for ``stat(values)``.

    Requires an explicit integer ``seed`` so callers never rely on global RNG state.
    """
    if seed is None:
        raise ValueError("bootstrap_ci requires an explicit integer seed")
    rng = np.random.default_rng(seed)
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan")
    samples = [
        float(stat(rng.choice(x, size=x.size, replace=True))) for _ in range(n)
    ]
    lo = float(np.percentile(samples, 100.0 * alpha / 2.0))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def _gmm1d_em(
    x: np.ndarray,
    k: int,
    *,
    iters: int = 800,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit a k-component 1-D Gaussian mixture by EM; return (weights, means, sds, ll)."""
    rng = np.random.default_rng(seed)
    quantiles = np.linspace(0.0, 100.0, k + 2)[1:-1]
    mu = np.percentile(x, quantiles) + rng.normal(0.0, 1e-3, k)
    sd = np.full(k, float(x.std()) + 1e-6)
    w = np.full(k, 1.0 / k)

    for _ in range(iters):
        comp = np.array(
            [w[j] * stats.norm.pdf(x, mu[j], max(float(sd[j]), 1e-9)) for j in range(k)]
        )
        resp = comp / (comp.sum(axis=0) + 1e-300)
        nk = resp.sum(axis=1)
        mu_new = (resp * x).sum(axis=1) / np.maximum(nk, 1e-9)
        sd_new = (
            np.sqrt((resp * (x - mu_new[:, None]) ** 2).sum(axis=1) / np.maximum(nk, 1e-9))
            + 1e-9
        )
        w_new = nk / len(x)
        converged = np.allclose(mu_new, mu, atol=1e-9) and np.allclose(w_new, w, atol=1e-9)
        mu, sd, w = mu_new, sd_new, w_new
        if converged:
            break

    ll = float(
        np.log(
            np.sum(
                [w[j] * stats.norm.pdf(x, mu[j], max(float(sd[j]), 1e-9)) for j in range(k)],
                axis=0,
            )
            + 1e-300
        ).sum()
    )
    order = np.argsort(mu)
    return w[order], mu[order], sd[order], ll


def bic_mixture(
    values: Sequence[float] | np.ndarray,
    k: int,
    *,
    seed: int = 20261127,
    iters: int = 800,
) -> float:
    """Return the BIC of a k-component 1-D Gaussian mixture fit to ``values``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    x = np.asarray(values, dtype=np.float64)
    n = x.size
    if n == 0:
        return float("nan")
    if k == 1:
        ll = float(stats.norm.logpdf(x, x.mean(), x.std(ddof=1) + 1e-9).sum())
        k_params = 2
    else:
        _, _, _, ll = _gmm1d_em(x, k, iters=iters, seed=seed)
        k_params = 3 * k - 1
    return float(-2.0 * ll + k_params * np.log(n))
