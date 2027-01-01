"""Mathematical ground-truth theorem verification tests."""

import numpy as np
import pytest

from dynamic_contract import (
    CPP_AVAILABLE,
    DSParams,
    HMParams,
    SannikovParams,
    ds06_security_terms,
    hm_principal_profit_given_beta,
    holmstrom_milgrom_exact,
    sannikov_first_best,
    simulate_ds06,
    simulate_sannikov,
    solve_ds06,
    solve_sannikov_1d,
)


def test_holmstrom_milgrom_optimality_and_agency_cost():
    params = HMParams(gamma=1.5, c_cost=1.2, sigma=0.7, horizon=2.0, outside_w=0.1)
    res = holmstrom_milgrom_exact(params)

    # Check exact closed-form beta* == 1 / (1 + gamma * c * sigma^2)
    expected_beta = 1.0 / (1.0 + 1.5 * 1.2 * 0.49)
    assert abs(res["beta_star"] - expected_beta) < 1e-13
    assert res["agency_cost"] > 0.0
    assert 0.0 < res["efficiency_ratio"] < 1.0

    # Verify global optimality against dense grid of linear slopes beta in [0, 1.5]
    pi_opt = hm_principal_profit_given_beta(params, res["beta_star"])
    assert abs(pi_opt - res["principal_sb"]) < 1e-12
    for beta in np.linspace(0.0, 1.5, 301):
        assert hm_principal_profit_given_beta(params, float(beta)) <= pi_opt + 1e-12

    # Vanishing noise recovers First-Best exactly
    p_zero = HMParams(gamma=1.5, c_cost=1.2, sigma=0.0, horizon=2.0, outside_w=0.1)
    r_zero = holmstrom_milgrom_exact(p_zero)
    assert abs(r_zero["beta_star"] - 1.0) < 1e-14
    assert abs(r_zero["agency_cost"]) < 1e-14


def test_demarz_sannikov_2006_boundary_concavity_and_security_equivalence():
    params = DSParams(r=0.05, gamma=0.08, mu=0.20, sigma=0.25, lam=0.40, liquidation=1.50)
    res = solve_ds06(params, n_out=251)

    # Boundary conditions
    assert res.boundary_residual < 1e-9
    assert abs(res.f_val[0] - params.liquidation) < 1e-9
    assert abs(res.f_prime[-1] - (-1.0)) < 1e-10
    assert abs(res.f_second[-1]) < 1e-10  # Super-contact F''(W*) = 0
    expected_f_wstar = (params.mu - params.gamma * res.w_star) / params.r
    assert abs(res.f_val[-1] - expected_f_wstar) < 1e-10

    # Strict concavity everywhere on [0, W*)
    assert np.all(res.f_second[:-1] < 1e-9)
    assert np.all(res.f_val <= params.mu / params.r + 1e-9)

    # Verify credit-line security mapping
    terms = ds06_security_terms(params, res.w_star)
    assert abs(terms["credit_line_limit"] - res.w_star / params.lam) < 1e-12

    if CPP_AVAILABLE:
        w0 = 0.5 * res.w_star
        mc = simulate_ds06(params, w0=w0, w_star=res.w_star, dt=0.005, n_steps=20000, n_paths=3000, seed=123)
        f_theory = float(np.interp(w0, res.w_grid, res.f_val))
        assert mc["max_security_equiv_err"] < 1e-12
        assert abs(mc["principal_mean"] - f_theory) < 4.5 * mc["principal_se"] + 0.08
        assert abs(mc["agent_mean"] - w0) < 0.05


def test_sannikov_2008_dominance_obstacle_and_noise_monotonicity():
    p_low = SannikovParams(r=0.10, sigma=0.40, c_h=1.0, gamma_h=0.40, w_max=1.4, n_grid=201)
    p_mid = SannikovParams(r=0.10, sigma=1.00, c_h=1.0, gamma_h=0.40, w_max=1.4, n_grid=201)
    p_hi = SannikovParams(r=0.10, sigma=1.60, c_h=1.0, gamma_h=0.40, w_max=1.4, n_grid=201)

    r_low = solve_sannikov_1d(p_low)
    r_mid = solve_sannikov_1d(p_mid)
    r_hi = solve_sannikov_1d(p_hi)

    for res in (r_low, r_mid, r_hi):
        assert res.residual < 1e-6
        assert np.all(res.f_val >= res.f_retire - 1e-8)
        assert np.all(res.f_val <= res.f_fb + 1e-2)  # Small FD O(dw) margin near sharp kink
        assert 0.0 < res.w_gp <= p_mid.w_max

    # Higher noise strictly lowers (or preserves at boundary) second-best value
    interior = slice(5, 100)
    assert np.mean(r_low.f_val[interior]) > np.mean(r_mid.f_val[interior]) > np.mean(r_hi.f_val[interior])

    # Verify First-Best limit as sigma -> 0
    f_fb, _, _ = sannikov_first_best(r_low.w_grid, p_low)
    gap_low = float(np.mean(f_fb[10:80] - r_low.f_val[10:80]))
    gap_mid = float(np.mean(f_fb[10:80] - r_mid.f_val[10:80]))
    assert gap_low < gap_mid

    # Verify Bellman / Promise-Keeping consistency via Monte Carlo rollout
    if CPP_AVAILABLE:
        w0 = 0.25
        sim = simulate_sannikov(
            r=p_mid.r, c_h_model=p_mid.c_h, gamma_h_model=p_mid.gamma_h,
            w_grid=r_mid.w_grid, pol_a=r_mid.effort, pol_c=r_mid.consumption, pol_ret=r_mid.retired,
            w0=w0, sigma0=p_mid.sigma, a_max=p_mid.a_max, l_term=p_mid.l_term,
            dt=0.01, n_steps=9000, n_paths=4000, seed=7,
        )
        f_pde = float(np.interp(w0, r_mid.w_grid, r_mid.f_val))
        assert abs(sim.agent_mean - w0) < 0.03
        assert abs(sim.principal_mean - f_pde) < 0.06
