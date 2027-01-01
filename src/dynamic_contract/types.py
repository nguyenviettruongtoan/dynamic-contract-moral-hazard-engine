"""Data structures for continuous-time dynamic contracting and moral hazard."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class HMParams:
    """Holmstrom-Milgrom (1987) CARA-Normal static/linear benchmark parameters."""

    gamma: float = 1.0        # Agent CARA absolute risk aversion
    c_cost: float = 1.0       # Quadratic effort cost coefficient: h(a) = 0.5 * c_cost * a^2
    sigma: float = 0.8        # Cash-flow volatility
    horizon: float = 1.0      # Contract horizon T
    outside_w: float = 0.0    # Agent reservation certainty equivalent w_0


@dataclass(frozen=True)
class DSParams:
    """DeMarzo-Sannikov (2006) risk-neutral limited-liability optimal security parameters."""

    r: float = 0.05           # Principal discount rate
    gamma: float = 0.08       # Agent discount rate (gamma > r)
    mu: float = 0.20          # Drift under high effort
    sigma: float = 0.25       # Cash-flow volatility
    lam: float = 0.40         # Private benefit fraction per unit diverted (0 < lam < 1)
    liquidation: float = 1.50 # Principal liquidation value L < mu / r


@dataclass(frozen=True)
class SannikovParams:
    """Sannikov (2008) continuous-time moral hazard with risk-averse agent (u(c) = sqrt(c))."""

    r: float = 0.10           # Common discount rate
    sigma: float = 1.0        # Cash-flow volatility
    c_h: float = 1.0          # Quadratic effort cost coeff: h(a) = gamma_h * a + 0.5 * c_h * a^2
    gamma_h: float = 0.40     # Linear effort cost coeff (>= 0)
    a_max: float = 2.5        # Maximum feasible effort
    c_max: float = 4.0        # Maximum consumption flow
    l_term: float = 0.0       # Principal payoff at termination (W = 0)
    w_max: float = 1.5        # Upper grid boundary (retirement region)
    n_grid: int = 301         # Grid points on [0, w_max]
    tol: float = 1e-10        # HJB-VI residual tolerance
    max_iter: int = 80        # Max Howard policy iterations


@dataclass(frozen=True)
class StochVolParams:
    """2D Stochastic-Volatility Moral Hazard extension on (W, sigma)."""

    r: float = 0.10
    c_h: float = 1.0
    gamma_h: float = 0.40
    a_max: float = 2.5
    c_max: float = 4.0
    l_term: float = 0.0
    w_max: float = 1.5
    sigma_min: float = 0.40
    sigma_max: float = 1.80
    sigma_bar: float = 1.00   # Mean-reversion level
    kappa_sigma: float = 0.50 # Mean-reversion speed
    nu_sigma: float = 0.25    # Vol-of-vol
    rho: float = 0.0          # Brownian correlation d<B, Z> = rho dt
    n_w: int = 121
    n_s: int = 25
    tol: float = 1e-7
    max_pi_iter: int = 60
    max_sor_iter: int = 1500
    sor_omega: float = 1.35


@dataclass
class DSResult:
    w_grid: np.ndarray
    f_val: np.ndarray
    f_prime: np.ndarray
    f_second: np.ndarray
    w_star: float
    credit_limit: float
    boundary_residual: float
    backend: str


@dataclass
class SannikovResult:
    w_grid: np.ndarray
    f_val: np.ndarray
    f_fb: np.ndarray
    f_retire: np.ndarray
    effort: np.ndarray
    consumption: np.ndarray
    sensitivity: np.ndarray
    retired: np.ndarray
    w_gp: float
    iterations: int
    residual: float
    backend: str


@dataclass
class StochVolResult:
    w_grid: np.ndarray
    sigma_grid: np.ndarray
    f_val: np.ndarray         # shape (n_w, n_s)
    effort: np.ndarray        # shape (n_w, n_s)
    consumption: np.ndarray   # shape (n_w, n_s)
    sensitivity: np.ndarray   # shape (n_w, n_s)
    retired: np.ndarray       # shape (n_w, n_s)
    iterations: int
    residual: float
    backend: str


@dataclass
class SimSummary:
    principal_mean: float
    principal_se: float
    agent_mean: float
    agent_se: float
    term_prob: float
    retire_prob: float
    mean_stop_time: float
    mean_effort: float
    mean_sensitivity: float
    std_sensitivity: float
    q25_sensitivity: float
    q75_sensitivity: float
    mean_consumption: float
    backend: str
