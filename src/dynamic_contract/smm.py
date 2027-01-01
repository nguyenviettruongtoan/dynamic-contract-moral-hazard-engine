"""Structural Simulated Method of Moments (SMM) for hidden moral hazard recovery.

Recovers unobservable agent effort-cost curvature (c_h), linear disutility (gamma_h),
and cash-flow noise (sigma) from observable compensation panel trajectories:
  - Termination rate, retirement rate, mean contract duration
  - Mean/std/quantiles of pay-performance sensitivity beta_t = h'(a_t)
  - Mean consumption payout c_t and average output/effort drift a_t
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .solvers import simulate_sannikov, solve_sannikov_1d
from .types import SannikovParams


MOMENT_NAMES = [
    "term_prob",
    "retire_prob",
    "mean_stop_time",
    "mean_effort",
    "mean_sensitivity",
    "std_sensitivity",
    "mean_consumption",
]


def extract_moments(
    c_h: float,
    sigma: float,
    gamma_h: float,
    *,
    base_params: SannikovParams,
    w0: float = 0.25,
    n_paths: int = 1500,
    dt: float = 0.02,
    n_steps: int = 3000,
    seed: int = 101,
    include_delta_moments: bool = True,
) -> np.ndarray:
    """Solve Sannikov contract at candidate parameters and simulate observable moments."""
    p = SannikovParams(
        r=base_params.r,
        sigma=float(sigma),
        c_h=float(c_h),
        gamma_h=float(gamma_h),
        a_max=base_params.a_max,
        c_max=base_params.c_max,
        l_term=base_params.l_term,
        w_max=base_params.w_max,
        n_grid=161,
        tol=1e-7,
        max_iter=50,
    )
    sol = solve_sannikov_1d(p)
    sim = simulate_sannikov(
        r=p.r,
        c_h_model=p.c_h,
        gamma_h_model=p.gamma_h,
        w_grid=sol.w_grid,
        pol_a=sol.effort,
        pol_c=sol.consumption,
        pol_ret=sol.retired,
        w0=w0,
        sigma0=p.sigma,
        a_max=p.a_max,
        l_term=p.l_term,
        dt=dt,
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )
    if include_delta_moments:
        return np.array([
            sim.term_prob,
            sim.retire_prob,
            sim.mean_stop_time / 50.0,
            sim.mean_effort,
            sim.mean_sensitivity,
            sim.std_sensitivity,
            sim.mean_consumption,
        ], dtype=np.float64)
    # Restricted moment set WITHOUT pay-performance delta moments (identification test)
    return np.array([
        sim.term_prob,
        sim.retire_prob,
        sim.mean_stop_time / 50.0,
        sim.mean_effort,
        sim.mean_consumption,
    ], dtype=np.float64)


def fit_smm_trial(
    target_moments: np.ndarray,
    *,
    base_params: SannikovParams,
    w0: float = 0.25,
    include_delta_moments: bool = True,
    sim_seed: int = 777,
    n_paths: int = 1200,
    maxiter: int = 70,
    init_theta: tuple[float, float, float] | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Estimate (c_h, sigma, gamma_h) via bounded Nelder-Mead SMM objective."""
    if weights is None:
        weights = np.ones_like(target_moments, dtype=np.float64)
        # Mildly upweight delta moments when present
        if include_delta_moments:
            weights[4] = 2.0
            weights[5] = 2.0

    # Transform to log/bounded space: x = [log(c_h), log(sigma), gamma_h]
    if init_theta is None:
        x0 = np.array([np.log(1.3), np.log(0.75), 0.25], dtype=np.float64)
    else:
        x0 = np.array([np.log(init_theta[0]), np.log(init_theta[1]), init_theta[2]], dtype=np.float64)

    bounds = [(np.log(0.35), np.log(3.5)), (np.log(0.30), np.log(2.5)), (0.02, 1.0)]

    def objective(x: np.ndarray) -> float:
        # Smooth box penalty outside feasible bounds
        pen = 0.0
        xc = x.copy()
        for k, (lo, hi) in enumerate(bounds):
            if xc[k] < lo:
                pen += 100.0 * (lo - xc[k]) ** 2
                xc[k] = lo
            elif xc[k] > hi:
                pen += 100.0 * (xc[k] - hi) ** 2
                xc[k] = hi
        c_h = float(np.exp(xc[0]))
        sigma = float(np.exp(xc[1]))
        gamma_h = float(xc[2])
        m = extract_moments(
            c_h, sigma, gamma_h,
            base_params=base_params,
            w0=w0,
            n_paths=n_paths,
            dt=0.025,
            n_steps=2400,
            seed=sim_seed,  # Common random numbers (CRN) for smooth SMM surface!
            include_delta_moments=include_delta_moments,
        )
        diff = m - target_moments
        return float(np.sum(weights * diff * diff) + pen)

    # Multi-start lightweight Nelder-Mead (2 deterministic starts)
    starts = [x0, np.array([np.log(0.70), np.log(1.35), 0.55], dtype=np.float64)]
    best_res = None
    for s in starts:
        res = minimize(
            objective,
            s,
            method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-5, "adaptive": True},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    x_hat = np.array([
        np.clip(best_res.x[0], *bounds[0]),
        np.clip(best_res.x[1], *bounds[1]),
        np.clip(best_res.x[2], *bounds[2]),
    ])
    return {
        "c_h_hat": float(np.exp(x_hat[0])),
        "sigma_hat": float(np.exp(x_hat[1])),
        "gamma_h_hat": float(x_hat[2]),
        "smm_loss": float(best_res.fun),
        "n_evals": int(best_res.nfev),
    }
