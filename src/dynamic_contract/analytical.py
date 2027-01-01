"""Exact analytical benchmarks and closed-form ground-truth theorems.

Provides machine-precision closed forms for:
  1. Holmstrom-Milgrom (1987) CARA-Normal optimal linear contract.
  2. First-Best observable-effort benchmark for Sannikov (2008) with u(c)=sqrt(c).
  3. DeMarzo-Sannikov (2006) boundary conditions and capital-structure mapping.
"""

from __future__ import annotations

import numpy as np
from .types import DSParams, HMParams, SannikovParams


def holmstrom_milgrom_exact(params: HMParams) -> dict[str, float]:
    """Closed-form solution for Holmstrom-Milgrom (1987)."""
    if params.c_cost <= 0 or params.horizon <= 0 or params.sigma < 0 or params.gamma < 0:
        raise ValueError("Invalid Holmstrom-Milgrom parameters.")

    denom = 1.0 + params.gamma * params.c_cost * (params.sigma ** 2)
    beta_star = 1.0 / denom
    effort_sb = beta_star / params.c_cost
    effort_fb = 1.0 / params.c_cost

    # Fixed pay alpha ensuring agent certainty equivalent == outside_w
    risk_prem = 0.5 * params.gamma * (beta_star ** 2) * (params.sigma ** 2) * params.horizon
    effort_cost = 0.5 * params.c_cost * (effort_sb ** 2) * params.horizon
    alpha_star = params.outside_w - beta_star * effort_sb * params.horizon + effort_cost + risk_prem

    pi_fb = 0.5 * params.horizon / params.c_cost - params.outside_w
    pi_sb = 0.5 * params.horizon / (params.c_cost * denom) - params.outside_w
    agency_cost = pi_fb - pi_sb
    efficiency = (pi_sb + params.outside_w) / (pi_fb + params.outside_w)

    return {
        "beta_star": float(beta_star),
        "alpha_star": float(alpha_star),
        "effort_sb": float(effort_sb),
        "effort_fb": float(effort_fb),
        "principal_fb": float(pi_fb),
        "principal_sb": float(pi_sb),
        "agency_cost": float(agency_cost),
        "efficiency_ratio": float(efficiency),
        "agent_ce": float(params.outside_w),
    }


def hm_principal_profit_given_beta(params: HMParams, beta: float) -> float:
    """Principal profit for any linear contract slope beta (with IC effort a = beta/c)."""
    a = beta / params.c_cost
    var_pen = 0.5 * params.gamma * (beta ** 2) * (params.sigma ** 2)
    return float((a - 0.5 * params.c_cost * a * a - var_pen) * params.horizon - params.outside_w)


def sannikov_retirement_value(w: np.ndarray | float) -> np.ndarray | float:
    """F_0(W) = -u^{-1}(W) = -W^2 for u(c) = sqrt(c) (W >= 0)."""
    w_arr = np.asarray(w, dtype=np.float64)
    out = -np.square(np.maximum(w_arr, 0.0))
    return float(out) if np.ndim(w) == 0 else out


def sannikov_first_best(w_grid: np.ndarray, params: SannikovParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact First-Best principal profit F^FB(W), effort a^FB(W), consumption c^FB(W).

    Solves max_{a in [0, a_max]} [ a - (max(W + h(a), 0))^2 ] where h(a) = gamma_h*a + 0.5*c_h*a^2.
    For interior a > 0, FOC is 1 - 2*(W + h(a))*(gamma_h + c_h*a) = 0 (strictly decreasing).
    """
    w = np.asarray(w_grid, dtype=np.float64)
    f_fb = np.empty_like(w)
    a_fb = np.empty_like(w)
    c_fb = np.empty_like(w)

    g = params.gamma_h
    ch = params.c_h
    amax = params.a_max

    def d_obj(a: float, wi: float) -> float:
        h = g * a + 0.5 * ch * a * a
        hp = g + ch * a
        return 1.0 - 2.0 * max(wi + h, 0.0) * hp

    for i, wi in enumerate(w):
        if d_obj(0.0, float(wi)) <= 0.0:
            a_opt = 0.0
        elif d_obj(amax, float(wi)) >= 0.0:
            a_opt = amax
        else:
            lo, hi = 0.0, amax
            for _ in range(64):
                mid = 0.5 * (lo + hi)
                if d_obj(mid, float(wi)) > 0.0:
                    lo = mid
                else:
                    hi = mid
            a_opt = 0.5 * (lo + hi)
        h_opt = g * a_opt + 0.5 * ch * a_opt * a_opt
        c_opt = max(float(wi) + h_opt, 0.0) ** 2
        a_fb[i] = a_opt
        c_fb[i] = c_opt
        f_fb[i] = a_opt - c_opt

    return f_fb, a_fb, c_fb


def ds06_first_best_value(params: DSParams) -> float:
    """First-best perpetual profit (no agency / infinite patience cost avoided)."""
    return float(params.mu / params.r)


def ds06_security_terms(params: DSParams, w_star: float) -> dict[str, float]:
    """DeMarzo-Sannikov (2006) Proposition 2 capital-structure implementation terms."""
    credit_limit = w_star / params.lam
    f_at_wstar = (params.mu - params.gamma * w_star) / params.r
    return {
        "inside_equity_share": float(params.lam),
        "outside_equity_share": float(1.0 - params.lam),
        "debt_coupon": float(params.mu),
        "credit_line_rate": float(params.gamma),
        "credit_line_limit": float(credit_limit),
        "payout_boundary_w_star": float(w_star),
        "value_at_payout_boundary": float(f_at_wstar),
        "termination_value": float(params.liquidation),
        "first_best_value": float(params.mu / params.r),
    }
