"""Tests for SMM moment extraction, baselines, stress-shock modes, and statistics."""

import numpy as np
import pytest

from dynamic_contract import CPP_AVAILABLE, SannikovParams, simulate_sannikov, solve_sannikov_1d
from dynamic_contract.baselines import make_fixed_salary_policy, make_static_linear_policy
from dynamic_contract.smm import extract_moments
from dynamic_contract.stats import mean_ci95, paired_comparison


def test_stats_ci95_and_paired_comparison():
    rng = np.random.default_rng(42)
    a = rng.normal(loc=1.0, scale=0.2, size=20)
    b = rng.normal(loc=0.5, scale=0.2, size=20)

    ci = mean_ci95(a, n_boot=500, seed=42)
    assert ci["ci95_low"] < ci["mean"] < ci["ci95_high"]
    assert ci["boot_low"] < ci["mean"] < ci["boot_high"]

    pc = paired_comparison(a, b)
    assert pc["mean_diff"] > 0.2
    assert pc["t_pvalue"] < 0.01
    assert pc["wilcoxon_pvalue"] < 0.01
    assert pc["cohens_dz"] > 1.0


@pytest.mark.skipif(not CPP_AVAILABLE, reason="Native C++17 library not built")
def test_optimal_contract_beats_fixed_salary_and_stress_modes_finite():
    params = SannikovParams(r=0.10, sigma=1.0, c_h=1.0, gamma_h=0.40, w_max=1.5, n_grid=161)
    opt = solve_sannikov_1d(params)
    _, a_fix, c_fix, r_fix = make_fixed_salary_policy(params, w_retire=opt.w_gp)
    _, a_lin, c_lin, r_lin = make_static_linear_policy(params, beta_const=0.65, w_retire=opt.w_gp)

    s_opt = simulate_sannikov(
        params.r, params.c_h, params.gamma_h, opt.w_grid, opt.effort, opt.consumption, opt.retired,
        w0=0.25, sigma0=params.sigma, dt=0.015, n_steps=4000, n_paths=1500, seed=42,
    )
    s_fix = simulate_sannikov(
        params.r, params.c_h, params.gamma_h, opt.w_grid, a_fix, c_fix, r_fix,
        w0=0.25, sigma0=params.sigma, dt=0.015, n_steps=4000, n_paths=1500, seed=42,
    )
    s_lin = simulate_sannikov(
        params.r, params.c_h, params.gamma_h, opt.w_grid, a_lin, c_lin, r_lin,
        w0=0.25, sigma0=params.sigma, dt=0.015, n_steps=4000, n_paths=1500, seed=42,
    )
    assert s_opt.principal_mean > s_fix.principal_mean
    assert np.isfinite(s_lin.principal_mean)

    # Student-t fat tails (mode=1) and Poisson downward jumps (mode=2) must stay finite
    s_t = simulate_sannikov(
        params.r, params.c_h, params.gamma_h, opt.w_grid, opt.effort, opt.consumption, opt.retired,
        w0=0.25, sigma0=params.sigma, dt=0.015, n_steps=2000, n_paths=500,
        shock_mode=1, student_df=4.0, seed=11,
    )
    s_j = simulate_sannikov(
        params.r, params.c_h, params.gamma_h, opt.w_grid, opt.effort, opt.consumption, opt.retired,
        w0=0.25, sigma0=params.sigma, dt=0.015, n_steps=2000, n_paths=500,
        shock_mode=2, jump_rate=0.5, jump_size=0.35, seed=12,
    )
    assert np.isfinite(s_t.principal_mean) and np.isfinite(s_j.principal_mean)

    # Moment vector shapes for SMM (full vs restricted)
    m_full = extract_moments(1.0, 1.0, 0.4, base_params=params, n_paths=300, n_steps=1000, seed=9, include_delta_moments=True)
    m_no_d = extract_moments(1.0, 1.0, 0.4, base_params=params, n_paths=300, n_steps=1000, seed=9, include_delta_moments=False)
    assert m_full.shape == (7,) and m_no_d.shape == (5,)
    assert np.all(np.isfinite(m_full)) and np.all(np.isfinite(m_no_d))
