"""Bit-tight C++17 vs pure-Python parity verification tests."""

import numpy as np
import pytest

from dynamic_contract import (
    CPP_AVAILABLE,
    DSParams,
    SannikovParams,
    StochVolParams,
    solve_ds06,
    solve_sannikov_1d,
    solve_stoch_vol_2d,
)


@pytest.mark.skipif(not CPP_AVAILABLE, reason="Native C++17 library not built")
def test_ds06_cpp_python_parity():
    params = DSParams(r=0.05, gamma=0.09, mu=0.22, sigma=0.30, lam=0.35, liquidation=1.20)
    cpp = solve_ds06(params, n_out=201, use_cpp=True)
    py = solve_ds06(params, n_out=201, use_cpp=False)

    assert cpp.backend == "cpp17"
    assert py.backend == "python"
    assert abs(cpp.w_star - py.w_star) < 1e-11
    assert np.max(np.abs(cpp.f_val - py.f_val)) < 1e-10
    assert np.max(np.abs(cpp.f_prime - py.f_prime)) < 1e-10
    assert np.max(np.abs(cpp.f_second - py.f_second)) < 1e-9


@pytest.mark.skipif(not CPP_AVAILABLE, reason="Native C++17 library not built")
def test_sannikov_1d_cpp_python_parity():
    params = SannikovParams(r=0.10, sigma=1.0, c_h=1.0, gamma_h=0.40, w_max=1.5, n_grid=151, tol=1e-9, max_iter=60)
    cpp = solve_sannikov_1d(params, use_cpp=True)
    py = solve_sannikov_1d(params, use_cpp=False)

    assert cpp.backend == "cpp17"
    assert py.backend == "python"
    assert np.max(np.abs(cpp.f_val - py.f_val)) < 1e-8
    assert np.max(np.abs(cpp.effort - py.effort)) < 1e-6
    assert np.max(np.abs(cpp.consumption - py.consumption)) < 1e-6
    assert np.array_equal(cpp.retired, py.retired)


@pytest.mark.skipif(not CPP_AVAILABLE, reason="Native C++17 library not built")
def test_stoch_vol_2d_reduces_to_1d_when_nu_zero():
    sv = StochVolParams(
        r=0.10, c_h=1.0, gamma_h=0.40, w_max=1.4,
        sigma_min=0.90, sigma_max=1.10, sigma_bar=1.0,
        kappa_sigma=0.0, nu_sigma=0.0, rho=0.0,
        n_w=81, n_s=9, tol=1e-6, max_pi_iter=40,
    )
    res2d = solve_stoch_vol_2d(sv)
    mid_j = sv.n_s // 2
    p1d = SannikovParams(r=0.10, sigma=res2d.sigma_grid[mid_j], c_h=1.0, gamma_h=0.40, w_max=1.4, n_grid=81, tol=1e-8)
    res1d = solve_sannikov_1d(p1d)

    assert res2d.residual < 1e-5
    assert np.max(np.abs(res2d.f_val[:, mid_j] - res1d.f_val)) < 1e-4
