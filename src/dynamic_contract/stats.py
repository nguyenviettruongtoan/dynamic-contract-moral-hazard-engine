"""Statistical inference utilities: bootstrap 95% CIs, paired tests, effect sizes."""

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats


def mean_ci95(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    """Compute sample mean, SD, parametric t-95% CI, and percentile bootstrap 95% CI."""
    x = np.asarray(values, dtype=np.float64)
    n = x.size
    if n == 0:
        raise ValueError("Empty array passed to mean_ci95.")
    mean = float(np.mean(x))
    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "std": 0.0,
            "ci95_low": mean,
            "ci95_high": mean,
            "boot_low": mean,
            "boot_high": mean,
        }
    std = float(np.std(x, ddof=1))
    se = std / np.sqrt(n)
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = x[idx].mean(axis=1)
    return {
        "n": int(n),
        "mean": mean,
        "std": std,
        "ci95_low": float(mean - t_crit * se),
        "ci95_high": float(mean + t_crit * se),
        "boot_low": float(np.quantile(boot_means, 0.025)),
        "boot_high": float(np.quantile(boot_means, 0.975)),
    }


def paired_comparison(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Paired t-test, Wilcoxon signed-rank test, and Cohen's d_z for (a - b)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or xa.size < 2:
        raise ValueError("Arrays must have identical shape with length >= 2.")
    diff = xa - xb
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    if std_d == 0.0:
        t_stat, t_p = (0.0 if mean_d == 0.0 else float(np.sign(mean_d) * np.inf)), (1.0 if mean_d == 0.0 else 0.0)
        d_z = 0.0
    else:
        t_res = sp_stats.ttest_rel(xa, xb)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
        d_z = float(mean_d / std_d)

    if np.allclose(diff, 0.0):
        w_stat, w_p = 0.0, 1.0
    else:
        w_res = sp_stats.wilcoxon(diff)
        w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)

    se = std_d / np.sqrt(diff.size)
    t_crit = float(sp_stats.t.ppf(0.975, df=diff.size - 1))
    return {
        "n": int(diff.size),
        "mean_diff": mean_d,
        "std_diff": std_d,
        "ci95_low": float(mean_d - t_crit * se),
        "ci95_high": float(mean_d + t_crit * se),
        "t_stat": t_stat,
        "t_pvalue": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_p,
        "cohens_dz": d_z,
    }
