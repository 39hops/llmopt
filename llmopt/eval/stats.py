"""Statistics for trustworthy evals: pass@k, bootstrap CIs, paired tests,
Wilson intervals, eval-noise estimation. Pure Python + numpy, no torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021, HumanEval).

    n samples drawn, c correct, probability >=1 correct in a random size-k
    subset: 1 - C(n-c, k) / C(n, k), computed stably in log space.
    """
    if n < 0 or k < 0:
        raise ValueError(f"n={n}, k={k} must be non-negative")
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if c < 0 or c > n:
        raise ValueError(f"c={c} out of range [0, {n}]")
    if k == 0 or c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    # Exact symmetry C(n-c, k) / C(n, k) = prod_{i=0}^{min(k,c)-1} (1 - max(k,c)/(n-i))
    # avoids catastrophic cancellation in lgamma(n-c+1) - lgamma(n+1) for small pass@k.
    s = min(k, c)
    m = max(k, c)
    log_fail = math.fsum(math.log1p(-m / (n - i)) for i in range(s))
    return -math.expm1(log_fail)


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


@dataclass(frozen=True)
class CI:
    point: float
    lo: float
    hi: float
    level: float


def bootstrap_ci(
    values,
    statistic=np.mean,
    *,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> CI:
    """Percentile bootstrap CI for statistic(values)."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = np.apply_along_axis(statistic, 1, values[idx])
    alpha = (1 - level) / 2
    return CI(
        point=float(statistic(values)),
        lo=float(np.quantile(boots, alpha)),
        hi=float(np.quantile(boots, 1 - alpha)),
        level=level,
    )


def paired_bootstrap_pvalue(
    a, b, *, n_boot: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Paired bootstrap test for mean(a) > mean(b) on per-item scores.

    Returns (mean_diff, p_value) where p_value approximates
    P(diff <= 0) under the bootstrap distribution. Standard for comparing
    two systems on the same eval items.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired test needs equal-length aligned scores")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    return float(diff.mean()), float((boot_means <= 0).mean())


def wilson_interval(successes: int, n: int, *, level: float = 0.95) -> CI:
    """Wilson score interval for a binomial proportion (better than normal
    approx at small n / extreme p)."""
    if n <= 0:
        raise ValueError("n must be > 0")
    if successes < 0 or successes > n:
        raise ValueError(f"successes={successes} out of range [0, {n}]")
    z = _z_for(level)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return CI(point=p, lo=max(0.0, center - half), hi=min(1.0, center + half), level=level)


def _z_for(level: float) -> float:
    # inverse normal CDF via Acklam-lite: only common levels needed
    table = {0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}
    if level in table:
        return table[level]
    # fallback: bisection on erf
    lo, hi = 0.0, 10.0
    target = (1 + level) / 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def eval_noise(run_scores) -> dict:
    """Cross-run noise summary: run_scores is [n_runs][n_items] of scores
    from repeated evals (different seeds/sampling). Returns per-run means,
    std of means, and the min detectable effect (~2 * std) -- if your
    improvement is below MDE, it's noise.
    """
    arr = np.asarray(run_scores, dtype=np.float64)
    means = arr.mean(axis=1)
    return {
        "run_means": means.tolist(),
        "mean": float(means.mean()),
        "std_of_means": float(means.std(ddof=1)) if len(means) > 1 else float("nan"),
        "min_detectable_effect": float(2 * means.std(ddof=1)) if len(means) > 1 else float("nan"),
    }


def _midranks(values: np.ndarray) -> np.ndarray:
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        vi = values[order[i]]
        while j + 1 < n and values[order[j + 1]] == vi:
            j += 1
        mid = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = mid
        i = j + 1
    return ranks


def spearman_midrank(a, b) -> float:
    """Tie-aware Spearman rank correlation rho_B using average midranks.

    Invariant to input row permutation even under heavy discrete ties
    (e.g. search node counts where 90%+ of problems share integer ties).
    Returns 0.0 when either input is constant or length < 2.
    """
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.ndim != 1 or xb.ndim != 1 or len(xa) != len(xb):
        raise ValueError("spearman_midrank expects aligned 1-D sequences")
    if not (np.isfinite(xa).all() and np.isfinite(xb).all()):
        raise ValueError("spearman_midrank requires finite inputs (no NaN/Inf)")
    if len(xa) < 2:
        return 0.0
    ra = _midranks(xa)
    rb = _midranks(xb)
    da = ra - ra.mean()
    db = rb - rb.mean()
    denom = float(np.sqrt((da * da).sum() * (db * db).sum()))
    if denom == 0.0:
        return 0.0
    return float(np.clip((da * db).sum() / denom, -1.0, 1.0))


def roc_auc_tie_aware(scores, labels) -> float:
    """Exact tie-aware Mann-Whitney / Wilcoxon ROC-AUC (`0.5` credit on ties).

    Computes `(sum_{p in pos, q in neg} [1(p > q) + 0.5 * 1(p == q)]) / (|pos|*|neg|)`
    in O(N log N) via midranks. Raises ValueError if all labels are identical.
    """
    s = np.asarray(scores, dtype=np.float64)
    y_raw = np.asarray(labels)
    if y_raw.dtype.kind == "f" and not np.isfinite(y_raw).all():
        raise ValueError("roc_auc_tie_aware requires finite labels")
    y = np.asarray(y_raw, dtype=np.int64)
    if s.ndim != 1 or y.ndim != 1 or len(s) != len(y):
        raise ValueError("roc_auc_tie_aware expects aligned 1-D sequences")
    if not np.isfinite(s).all():
        raise ValueError("roc_auc_tie_aware requires finite scores (no NaN/Inf)")
    pos_mask = y > 0
    n_pos = int(pos_mask.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc_tie_aware requires at least one positive and one negative")
    ranks = _midranks(s)
    rank_sum_pos = float(ranks[pos_mask].sum())
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) * 0.5
    return u_stat / (n_pos * n_neg)
