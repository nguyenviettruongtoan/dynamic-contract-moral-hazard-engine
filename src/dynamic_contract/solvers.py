"""Unified solver and simulator facade (dispatches native C++17 or Python reference)."""

from __future__ import annotations

import numpy as np

from ._cpp_bridge import (
    CPP_AVAILABLE,
    cpp_mc_simulate_ds06,
    cpp_mc_simulate_sannikov,
    cpp_solve_ds06,
    cpp_solve_sannikov_1d,
    cpp_solve_stoch_vol_2d,
)
from .analytical import sannikov_first_best
from .solvers_py import py_solve_ds06, py_solve_sannikov_1d
from .types import (
    DSParams,
    DSResult,
    SannikovParams,
    SannikovResult,
    SimSummary,
    StochVolParams,
    StochVolResult,
)


def solve_ds06(params: DSParams, n_out: int = 251, use_cpp: bool = True) -> DSResult:
    """Solve DeMarzo-Sannikov (2006) risk-neutral limited-liability optimal contract."""
    if use_cpp and CPP_AVAILABLE:
        w, f, fp, fpp, w_star, res = cpp_solve_ds06(
            params.r, params.gamma, params.mu, params.sigma,
            params.lam, params.liquidation, n_out,
        )
        backend = "cpp17"
    else:
        w, f, fp, fpp, w_star, res = py_solve_ds06(
            params.r, params.gamma, params.mu, params.sigma,
            params.lam, params.liquidation, n_out,
        )
        backend = "python"

    return DSResult(
        w_grid=w,
        f_val=f,
        f_prime=fp,
        f_second=fpp,
        w_star=w_star,
        credit_limit=w_star / params.lam,
        boundary_residual=res,
        backend=backend,
    )


def solve_sannikov_1d(params: SannikovParams, use_cpp: bool = True) -> SannikovResult:
    """Solve 1D Sannikov (2008) risk-averse moral hazard HJB-VI."""
    if use_cpp and CPP_AVAILABLE:
        w, f, a, c, ret, iters, res = cpp_solve_sannikov_1d(
            params.r, params.sigma, params.c_h, params.gamma_h,
            params.a_max, params.c_max, params.l_term, params.w_max,
            params.n_grid, params.tol, params.max_iter,
        )
        backend = "cpp17"
    else:
        w, f, a, c, ret, iters, res = py_solve_sannikov_1d(
            params.r, params.sigma, params.c_h, params.gamma_h,
            params.a_max, params.c_max, params.l_term, params.w_max,
            params.n_grid, params.tol, params.max_iter,
        )
        backend = "python"

    f_fb, _, _ = sannikov_first_best(w, params)
    f_ret = -np.square(w)
    sens = np.where(a > 1e-9, params.gamma_h + params.c_h * a, 0.0)
    ret_idx = np.where(ret == 1)[0]
    w_gp = float(w[ret_idx[0]]) if ret_idx.size > 0 else float(params.w_max)

    return SannikovResult(
        w_grid=w,
        f_val=f,
        f_fb=f_fb,
        f_retire=f_ret,
        effort=a,
        consumption=c,
        sensitivity=sens,
        retired=ret,
        w_gp=w_gp,
        iterations=iters,
        residual=res,
        backend=backend,
    )


def solve_stoch_vol_2d(params: StochVolParams) -> StochVolResult:
    """Solve 2D Stochastic-Volatility Moral Hazard HJB-VI (native C++17 kernel)."""
    if not CPP_AVAILABLE:
        raise RuntimeError("Native C++17 kernel is required for solve_stoch_vol_2d. Run `python build_cpp.py`.")

    w, s, f, a, c, ret, iters, res = cpp_solve_stoch_vol_2d(
        params.r, params.c_h, params.gamma_h, params.a_max, params.c_max,
        params.l_term, params.w_max,
        params.sigma_min, params.sigma_max, params.sigma_bar,
        params.kappa_sigma, params.nu_sigma, params.rho,
        params.n_w, params.n_s, params.tol,
        params.max_pi_iter, params.max_sor_iter, params.sor_omega,
    )
    sens = np.where(a > 1e-9, params.gamma_h + params.c_h * a, 0.0)

    return StochVolResult(
        w_grid=w,
        sigma_grid=s,
        f_val=f,
        effort=a,
        consumption=c,
        sensitivity=sens,
        retired=ret,
        iterations=iters,
        residual=res,
        backend="cpp17",
    )


def simulate_sannikov(
    r: float,
    c_h_model: float,
    gamma_h_model: float,
    w_grid: np.ndarray,
    pol_a: np.ndarray,
    pol_c: np.ndarray,
    pol_ret: np.ndarray,
    w0: float,
    sigma0: float,
    *,
    c_h_true: float | None = None,
    gamma_h_true: float | None = None,
    a_max: float = 2.5,
    l_term: float = 0.0,
    s_grid: np.ndarray | None = None,
    sigma_bar: float | None = None,
    kappa_sigma: float = 0.0,
    nu_sigma: float = 0.0,
    rho: float = 0.0,
    dt: float = 0.01,
    n_steps: int = 8000,
    n_paths: int = 4000,
    shock_mode: int = 0,
    student_df: float = 4.0,
    jump_rate: float = 0.0,
    jump_size: float = 0.0,
    diversion_rate: float = 0.0,
    seed: int = 42,
) -> SimSummary:
    """Euler-Maruyama Monte Carlo rollout for any 1D or 2D Sannikov contract policy."""
    if not CPP_AVAILABLE:
        raise RuntimeError("Native C++17 kernel is required for simulate_sannikov. Run `python build_cpp.py`.")

    sg = np.array([sigma0], dtype=np.float64) if s_grid is None else np.asarray(s_grid, dtype=np.float64)
    stats = cpp_mc_simulate_sannikov(
        r=r,
        c_h_model=c_h_model,
        gamma_h_model=gamma_h_model,
        c_h_true=c_h_model if c_h_true is None else c_h_true,
        gamma_h_true=gamma_h_model if gamma_h_true is None else gamma_h_true,
        a_max=a_max,
        l_term=l_term,
        w0=w0,
        sigma0=sigma0,
        sigma_bar=sigma0 if sigma_bar is None else sigma_bar,
        kappa_sigma=kappa_sigma,
        nu_sigma=nu_sigma,
        rho=rho,
        w_grid=w_grid,
        s_grid=sg,
        pol_a=pol_a,
        pol_c=pol_c,
        pol_ret=pol_ret,
        dt=dt,
        n_steps=n_steps,
        n_paths=n_paths,
        shock_mode=shock_mode,
        student_df=student_df,
        jump_rate=jump_rate,
        jump_size=jump_size,
        diversion_rate=diversion_rate,
        seed=seed,
    )
    return SimSummary(
        principal_mean=float(stats[0]),
        principal_se=float(stats[1]),
        agent_mean=float(stats[2]),
        agent_se=float(stats[3]),
        term_prob=float(stats[4]),
        retire_prob=float(stats[5]),
        mean_stop_time=float(stats[6]),
        mean_effort=float(stats[7]),
        mean_sensitivity=float(stats[8]),
        std_sensitivity=float(stats[9]),
        q25_sensitivity=float(stats[10]),
        q75_sensitivity=float(stats[11]),
        mean_consumption=float(stats[12]),
        backend="cpp17",
    )


def simulate_ds06(
    params: DSParams,
    w0: float,
    w_star: float,
    dt: float = 0.005,
    n_steps: int = 20000,
    n_paths: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    """Verify DeMarzo-Sannikov (2006) capital-structure implementation via C++17 MC."""
    if not CPP_AVAILABLE:
        raise RuntimeError("Native C++17 kernel is required for simulate_ds06. Run `python build_cpp.py`.")

    stats = cpp_mc_simulate_ds06(
        params.r, params.gamma, params.mu, params.sigma, params.lam, params.liquidation,
        w0, w_star, dt, n_steps, n_paths, seed,
    )
    return {
        "principal_mean": float(stats[0]),
        "principal_se": float(stats[1]),
        "agent_mean": float(stats[2]),
        "default_prob": float(stats[3]),
        "mean_stop_time": float(stats[4]),
        "max_security_equiv_err": float(stats[5]),
    }
