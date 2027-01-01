"""Strong baseline contracts for benchmarking the optimal dynamic Sannikov contract."""

from __future__ import annotations

import numpy as np
from .types import SannikovParams


def make_static_linear_policy(
    params: SannikovParams,
    beta_const: float,
    w_retire: float | None = None,
    c_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Constant-delta linear contract (Holmstrom-Milgrom style) with optional retirement cap.

    Agent gets constant pay-performance sensitivity beta_const (inducing effort
    a = clip((beta_const - gamma_h)/c_h, 0, a_max)) and consumption rule c = c_ratio * W^2.
    """
    w = np.linspace(0.0, params.w_max, params.n_grid, dtype=np.float64)
    w_gp = params.w_max if w_retire is None else float(w_retire)
    retired = (w >= w_gp).astype(np.int32)
    retired[0] = 0
    retired[-1] = 1

    a_const = float(np.clip((beta_const - params.gamma_h) / params.c_h, 0.0, params.a_max))
    effort = np.where(retired == 1, 0.0, a_const)
    cons = np.where(retired == 1, np.square(w), np.clip(c_ratio * np.square(w), 0.0, params.c_max))
    return w, effort, cons, retired


def make_fixed_salary_policy(
    params: SannikovParams,
    w_retire: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-incentive fixed-wage baseline (beta = 0, a = 0, annuity consumption c = W^2)."""
    return make_static_linear_policy(params, beta_const=0.0, w_retire=w_retire, c_ratio=1.0)


def make_myopic_1d_slice_policy(
    sol_1d_effort: np.ndarray,
    sol_1d_cons: np.ndarray,
    sol_1d_ret: np.ndarray,
    n_s: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Repeat a volatility-blind 1D Sannikov policy across all sigma slices (for 2D ablation)."""
    a2d = np.repeat(sol_1d_effort[:, None], n_s, axis=1)
    c2d = np.repeat(sol_1d_cons[:, None], n_s, axis=1)
    r2d = np.repeat(sol_1d_ret[:, None], n_s, axis=1)
    return a2d, c2d, r2d


def make_high_powered_equity_policy(
    params: SannikovParams,
    w_retire: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggressive equity-heavy baseline (constant beta = gamma_h + c_h * a_fb_proxy)."""
    # First-best-like effort proxy ignoring noise variance penalty
    beta_agg = params.gamma_h + params.c_h * min(params.a_max, 0.85)
    return make_static_linear_policy(params, beta_const=beta_agg, w_retire=w_retire, c_ratio=0.90)
