"""Zero-copy ctypes bridge for the native C++17 dynamic contract kernel."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform

import numpy as np


_PKG_DIR = Path(__file__).resolve().parent


def _candidate_lib_path() -> Path:
    system = platform.system().lower()
    if system == "windows":
        return _PKG_DIR / "contract_core.dll"
    if system == "darwin":
        return _PKG_DIR / "libcontract_core.dylib"
    return _PKG_DIR / "libcontract_core.so"


LIB_PATH = _candidate_lib_path()
_LIB = None
CPP_AVAILABLE = False

try:
    if LIB_PATH.exists():
        if platform.system().lower() == "windows" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(_PKG_DIR))
        _LIB = ctypes.CDLL(str(LIB_PATH))

        _dptr = ctypes.POINTER(ctypes.c_double)
        _iptr = ctypes.POINTER(ctypes.c_int)

        _LIB.dc_solve_ds06.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, _dptr, _dptr, _dptr, _dptr, _dptr, _dptr,
        ]
        _LIB.dc_solve_ds06.restype = ctypes.c_int

        _LIB.dc_solve_sannikov_1d.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_int,
            _dptr, _dptr, _dptr, _dptr, _iptr, _iptr, _dptr,
        ]
        _LIB.dc_solve_sannikov_1d.restype = ctypes.c_int

        _LIB.dc_solve_stoch_vol_2d.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_double,
            _dptr, _dptr, _dptr, _dptr, _dptr, _iptr, _iptr, _dptr,
        ]
        _LIB.dc_solve_stoch_vol_2d.restype = ctypes.c_int

        _LIB.dc_mc_simulate_sannikov.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            _dptr, ctypes.c_int, _dptr, ctypes.c_int,
            _dptr, _dptr, _iptr,
            ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_uint64, _dptr,
        ]
        _LIB.dc_mc_simulate_sannikov.restype = ctypes.c_int

        _LIB.dc_mc_simulate_ds06.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, _dptr,
        ]
        _LIB.dc_mc_simulate_ds06.restype = ctypes.c_int

        CPP_AVAILABLE = True
except OSError:
    _LIB = None
    CPP_AVAILABLE = False


def _as_dptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _as_iptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def cpp_solve_ds06(r, gamma, mu, sigma, lam, liquidation, n_out=251):
    w = np.empty(n_out, dtype=np.float64)
    f = np.empty(n_out, dtype=np.float64)
    fp = np.empty(n_out, dtype=np.float64)
    fpp = np.empty(n_out, dtype=np.float64)
    w_star = ctypes.c_double(0.0)
    res = ctypes.c_double(0.0)
    rc = _LIB.dc_solve_ds06(
        r, gamma, mu, sigma, lam, liquidation, n_out,
        _as_dptr(w), _as_dptr(f), _as_dptr(fp), _as_dptr(fpp),
        ctypes.byref(w_star), ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"dc_solve_ds06 failed with error code {rc}")
    return w, f, fp, fpp, float(w_star.value), float(res.value)


def cpp_solve_sannikov_1d(r, sigma, c_h, gamma_h, a_max, c_max, l_term, w_max, n_grid, tol, max_iter):
    w = np.empty(n_grid, dtype=np.float64)
    f = np.empty(n_grid, dtype=np.float64)
    a = np.empty(n_grid, dtype=np.float64)
    c = np.empty(n_grid, dtype=np.float64)
    ret = np.empty(n_grid, dtype=np.int32)
    iters = ctypes.c_int(0)
    res = ctypes.c_double(0.0)
    rc = _LIB.dc_solve_sannikov_1d(
        r, sigma, c_h, gamma_h, a_max, c_max, l_term, w_max, n_grid, tol, max_iter,
        _as_dptr(w), _as_dptr(f), _as_dptr(a), _as_dptr(c), _as_iptr(ret),
        ctypes.byref(iters), ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"dc_solve_sannikov_1d failed with error code {rc}")
    return w, f, a, c, ret, int(iters.value), float(res.value)


def cpp_solve_stoch_vol_2d(
    r, c_h, gamma_h, a_max, c_max, l_term, w_max,
    sigma_min, sigma_max, sigma_bar, kappa_sigma, nu_sigma, rho,
    n_w, n_s, tol, max_pi_iter, max_sor_iter, sor_omega,
):
    w = np.empty(n_w, dtype=np.float64)
    s = np.empty(n_s, dtype=np.float64)
    n_tot = n_w * n_s
    f = np.empty(n_tot, dtype=np.float64)
    a = np.empty(n_tot, dtype=np.float64)
    c = np.empty(n_tot, dtype=np.float64)
    ret = np.empty(n_tot, dtype=np.int32)
    iters = ctypes.c_int(0)
    res = ctypes.c_double(0.0)
    rc = _LIB.dc_solve_stoch_vol_2d(
        r, c_h, gamma_h, a_max, c_max, l_term, w_max,
        sigma_min, sigma_max, sigma_bar, kappa_sigma, nu_sigma, rho,
        n_w, n_s, tol, max_pi_iter, max_sor_iter, sor_omega,
        _as_dptr(w), _as_dptr(s), _as_dptr(f), _as_dptr(a), _as_dptr(c), _as_iptr(ret),
        ctypes.byref(iters), ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"dc_solve_stoch_vol_2d failed with error code {rc}")
    return (
        w, s,
        f.reshape(n_w, n_s), a.reshape(n_w, n_s),
        c.reshape(n_w, n_s), ret.reshape(n_w, n_s),
        int(iters.value), float(res.value),
    )


def cpp_mc_simulate_sannikov(
    r, c_h_model, gamma_h_model, c_h_true, gamma_h_true, a_max, l_term,
    w0, sigma0, sigma_bar, kappa_sigma, nu_sigma, rho,
    w_grid, s_grid, pol_a, pol_c, pol_ret,
    dt, n_steps, n_paths, shock_mode=0, student_df=4.0,
    jump_rate=0.0, jump_size=0.0, diversion_rate=0.0, seed=42,
):
    w_arr = np.ascontiguousarray(w_grid, dtype=np.float64)
    s_arr = np.ascontiguousarray(s_grid, dtype=np.float64)
    a_arr = np.ascontiguousarray(pol_a, dtype=np.float64)
    c_arr = np.ascontiguousarray(pol_c, dtype=np.float64)
    r_arr = np.ascontiguousarray(pol_ret, dtype=np.int32)
    stats = np.empty(13, dtype=np.float64)
    rc = _LIB.dc_mc_simulate_sannikov(
        r, c_h_model, gamma_h_model, c_h_true, gamma_h_true, a_max, l_term,
        w0, sigma0, sigma_bar, kappa_sigma, nu_sigma, rho,
        _as_dptr(w_arr), w_arr.size, _as_dptr(s_arr), s_arr.size,
        _as_dptr(a_arr), _as_dptr(c_arr), _as_iptr(r_arr),
        dt, n_steps, n_paths, shock_mode, student_df,
        jump_rate, jump_size, diversion_rate, int(seed), _as_dptr(stats),
    )
    if rc != 0:
        raise RuntimeError(f"dc_mc_simulate_sannikov failed with error code {rc}")
    return stats


def cpp_mc_simulate_ds06(r, gamma, mu, sigma, lam, liquidation, w0, w_star, dt, n_steps, n_paths, seed=42):
    stats = np.empty(6, dtype=np.float64)
    rc = _LIB.dc_mc_simulate_ds06(
        r, gamma, mu, sigma, lam, liquidation, w0, w_star,
        dt, n_steps, n_paths, int(seed), _as_dptr(stats),
    )
    if rc != 0:
        raise RuntimeError(f"dc_mc_simulate_ds06 failed with error code {rc}")
    return stats
