"""Experiment 1: Exact analytical theorems, DS(2006) security mapping, Sannikov 1D, and C++17 benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from dynamic_contract import (
    CPP_AVAILABLE,
    DSParams,
    HMParams,
    SannikovParams,
    ds06_security_terms,
    holmstrom_milgrom_exact,
    sannikov_first_best,
    simulate_ds06,
    simulate_sannikov,
    solve_ds06,
    solve_sannikov_1d,
)
from dynamic_contract.stats import mean_ci95

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def run_exp1() -> dict:
    REPORTS.mkdir(parents=True, exist_ok=True)
    print("[exp1] Running Holmstrom-Milgrom (1987) exact benchmark...")

    hm_rows = []
    for gamma in (0.5, 1.0, 2.0):
        for sigma in np.linspace(0.0, 2.0, 21):
            res = holmstrom_milgrom_exact(HMParams(gamma=gamma, c_cost=1.0, sigma=float(sigma), horizon=1.0))
            hm_rows.append({"gamma": gamma, "sigma": float(sigma), **res})
    pd.DataFrame(hm_rows).to_csv(REPORTS / "hm87_curve.csv", index=False)

    print("[exp1] Running DeMarzo-Sannikov (2006) free-boundary ODE & MC security verification...")
    ds_base = DSParams(r=0.05, gamma=0.08, mu=0.20, sigma=0.25, lam=0.40, liquidation=1.50)
    ds_sol = solve_ds06(ds_base, n_out=251, use_cpp=True)
    ds_terms = ds06_security_terms(ds_base, ds_sol.w_star)

    pd.DataFrame({
        "w": ds_sol.w_grid,
        "credit_balance_m": ds_sol.w_grid / ds_base.lam,
        "f_val": ds_sol.f_val,
        "f_prime": ds_sol.f_prime,
        "f_second": ds_sol.f_second,
        "first_best": np.full_like(ds_sol.w_grid, ds_base.mu / ds_base.r),
    }).to_csv(REPORTS / "ds06_curve.csv", index=False)

    # 10-seed MC verification at W0 = 0.5 * W*
    w0_ds = 0.5 * ds_sol.w_star
    f_ds_theory = float(np.interp(w0_ds, ds_sol.w_grid, ds_sol.f_val))
    ds_mc_p, ds_mc_a, ds_eq_errs = [], [], []
    for seed in range(100, 110):
        mc = simulate_ds06(ds_base, w0=w0_ds, w_star=ds_sol.w_star, dt=0.005, n_steps=20000, n_paths=2000, seed=seed)
        ds_mc_p.append(mc["principal_mean"])
        ds_mc_a.append(mc["agent_mean"])
        ds_eq_errs.append(mc["max_security_equiv_err"])

    ds_comp_rows = []
    for lam in (0.25, 0.40, 0.55, 0.70):
        for sigma in (0.15, 0.25, 0.40, 0.60):
            p = DSParams(r=0.05, gamma=0.08, mu=0.20, sigma=sigma, lam=lam, liquidation=1.50)
            sol = solve_ds06(p, n_out=201, use_cpp=True)
            ds_comp_rows.append({
                "lam": lam,
                "sigma": sigma,
                "w_star": sol.w_star,
                "credit_limit": sol.credit_limit,
                "f_at_wstar": float(sol.f_val[-1]),
                "f_peak": float(np.max(sol.f_val)),
                "boundary_residual": sol.boundary_residual,
                "max_f_second": float(np.max(sol.f_second[:-1])),
            })
    pd.DataFrame(ds_comp_rows).to_csv(REPORTS / "ds06_comparative_statics.csv", index=False)

    print("[exp1] Running Sannikov (2008) 1D HJB-VI & noise sweep...")
    san_base = SannikovParams(r=0.10, sigma=1.0, c_h=1.0, gamma_h=0.40, w_max=1.5, n_grid=301, tol=1e-10, max_iter=80)
    san_sol = solve_sannikov_1d(san_base, use_cpp=True)
    _, a_fb, c_fb = sannikov_first_best(san_sol.w_grid, san_base)
    pd.DataFrame({
        "w": san_sol.w_grid,
        "f_sb": san_sol.f_val,
        "f_fb": san_sol.f_fb,
        "f_retire": san_sol.f_retire,
        "effort_sb": san_sol.effort,
        "effort_fb": a_fb,
        "consumption_sb": san_sol.consumption,
        "consumption_fb": c_fb,
        "sensitivity": san_sol.sensitivity,
        "retired": san_sol.retired,
    }).to_csv(REPORTS / "sannikov_1d_curve.csv", index=False)

    # Promise-keeping & Bellman MC verification for Sannikov 1D
    w0_san = 0.25
    f_san_theory = float(np.interp(w0_san, san_sol.w_grid, san_sol.f_val))
    san_mc_p, san_mc_a, san_term, san_ret = [], [], [], []
    for seed in range(200, 210):
        sim = simulate_sannikov(
            r=san_base.r, c_h_model=san_base.c_h, gamma_h_model=san_base.gamma_h,
            w_grid=san_sol.w_grid, pol_a=san_sol.effort, pol_c=san_sol.consumption, pol_ret=san_sol.retired,
            w0=w0_san, sigma0=san_base.sigma, a_max=san_base.a_max, l_term=san_base.l_term,
            dt=0.01, n_steps=9000, n_paths=2000, seed=seed,
        )
        san_mc_p.append(sim.principal_mean)
        san_mc_a.append(sim.agent_mean)
        san_term.append(sim.term_prob)
        san_ret.append(sim.retire_prob)

    noise_rows = []
    for sigma in (0.20, 0.40, 0.70, 1.00, 1.30, 1.60, 2.00):
        p = SannikovParams(r=0.10, sigma=sigma, c_h=1.0, gamma_h=0.40, w_max=1.5, n_grid=301, tol=1e-9, max_iter=80)
        s = solve_sannikov_1d(p, use_cpp=True)
        w_eval = 0.25
        f_sb_e = float(np.interp(w_eval, s.w_grid, s.f_val))
        f_fb_e = float(np.interp(w_eval, s.w_grid, s.f_fb))
        noise_rows.append({
            "sigma": sigma,
            "w_eval": w_eval,
            "f_sb_at_025": f_sb_e,
            "f_fb_at_025": f_fb_e,
            "agency_gap": f_fb_e - f_sb_e,
            "efficiency_pct": 100.0 * f_sb_e / max(f_fb_e, 1e-9),
            "peak_f_sb": float(np.max(s.f_val)),
            "w_gp": s.w_gp,
            "mean_effort_active": float(np.mean(s.effort[s.retired == 0])),
            "iterations": s.iterations,
            "residual": s.residual,
        })
    pd.DataFrame(noise_rows).to_csv(REPORTS / "sannikov_noise_sweep.csv", index=False)

    print("[exp1] Benchmarking native C++17 vs pure Python...")
    bench_rows = []
    # DS06 batch benchmark (20 parameter sets)
    ds_batch = [
        DSParams(r=0.05, gamma=0.08, mu=0.20, sigma=0.15 + 0.02 * k, lam=0.30 + 0.02 * k, liquidation=1.2 + 0.02 * k)
        for k in range(20)
    ]
    t0 = time.perf_counter()
    ds_cpp_w = [solve_ds06(p, n_out=251, use_cpp=True).w_star for p in ds_batch]
    t_ds_cpp = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    ds_py_w = [solve_ds06(p, n_out=251, use_cpp=False).w_star for p in ds_batch]
    t_ds_py = (time.perf_counter() - t0) * 1000.0
    bench_rows.append({
        "kernel": "DS06_RK4_Shooting_x20",
        "grid_n": 251,
        "cpp_ms": t_ds_cpp,
        "python_ms": t_ds_py,
        "speedup": t_ds_py / max(t_ds_cpp, 1e-6),
        "max_abs_diff": float(np.max(np.abs(np.array(ds_cpp_w) - np.array(ds_py_w)))),
    })

    for ng in (101, 201, 401, 601):
        p = SannikovParams(r=0.10, sigma=1.0, c_h=1.0, gamma_h=0.40, w_max=1.5, n_grid=ng, tol=1e-9, max_iter=60)
        # Warmup
        solve_sannikov_1d(p, use_cpp=True)
        n_rep = 5 if ng <= 401 else 3
        cpp_times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            sc = solve_sannikov_1d(p, use_cpp=True)
            cpp_times.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        sp = solve_sannikov_1d(p, use_cpp=False)
        t_py = (time.perf_counter() - t0) * 1000.0
        t_cpp = float(np.median(cpp_times))
        bench_rows.append({
            "kernel": "Sannikov_1D_Howard_PI",
            "grid_n": ng,
            "cpp_ms": t_cpp,
            "python_ms": t_py,
            "speedup": t_py / max(t_cpp, 1e-6),
            "max_abs_diff": float(np.max(np.abs(sc.f_val - sp.f_val))),
        })
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(REPORTS / "cpp_benchmark.csv", index=False)

    summary = {
        "cpp_available": CPP_AVAILABLE,
        "ds06_base": {
            "terms": ds_terms,
            "boundary_residual": ds_sol.boundary_residual,
            "w0_verified": w0_ds,
            "f_theory": f_ds_theory,
            "mc_principal": mean_ci95(np.array(ds_mc_p)),
            "mc_agent": mean_ci95(np.array(ds_mc_a)),
            "max_security_equiv_err": float(np.max(ds_eq_errs)),
        },
        "sannikov_base": {
            "w_gp": san_sol.w_gp,
            "iterations": san_sol.iterations,
            "residual": san_sol.residual,
            "w0_verified": w0_san,
            "f_theory": f_san_theory,
            "f_fb_at_w0": float(np.interp(w0_san, san_sol.w_grid, san_sol.f_fb)),
            "mc_principal": mean_ci95(np.array(san_mc_p)),
            "mc_agent": mean_ci95(np.array(san_mc_a)),
            "term_prob": mean_ci95(np.array(san_term)),
            "retire_prob": mean_ci95(np.array(san_ret)),
        },
        "max_cpp_speedup": float(df_bench["speedup"].max()),
        "max_parity_diff": float(df_bench["max_abs_diff"].max()),
    }
    (REPORTS / "benchmarks_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[exp1] Done. Max C++17 speedup: {summary['max_cpp_speedup']:.1f}x | Max parity diff: {summary['max_parity_diff']:.2e}")
    return summary


if __name__ == "__main__":
    run_exp1()
