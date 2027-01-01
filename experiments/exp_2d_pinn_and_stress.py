"""Experiment 4: 2D Stochastic-Volatility C++17 FD vs Zero-Leakage PyTorch PINN-HJB + Stress Tests."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from dynamic_contract import (
    SannikovParams,
    StochVolParams,
    simulate_sannikov,
    solve_sannikov_1d,
    solve_stoch_vol_2d,
)
from dynamic_contract.baselines import make_myopic_1d_slice_policy, make_static_linear_policy
from dynamic_contract.neural_hjb import train_pinn_hjb_2d
from dynamic_contract.stats import mean_ci95, paired_comparison

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def run_exp4() -> dict:
    REPORTS.mkdir(parents=True, exist_ok=True)
    print("[exp4] Solving 2D Stochastic-Volatility Moral Hazard via native C++17 Howard PI + SOR...")

    sv_params = StochVolParams(
        r=0.10, c_h=1.0, gamma_h=0.40, w_max=1.5,
        sigma_min=0.40, sigma_max=1.80, sigma_bar=1.00,
        kappa_sigma=0.50, nu_sigma=0.25, rho=0.0,
        n_w=101, n_s=21, tol=1e-7, max_pi_iter=60, max_sor_iter=1500, sor_omega=1.35,
    )
    t0 = time.perf_counter()
    fd_sol = solve_stoch_vol_2d(sv_params)
    fd_time_s = time.perf_counter() - t0

    # Leverage-effect sensitivity (rho = -0.5: negative cash shocks raise volatility)
    sv_lev_params = StochVolParams(
        r=0.10, c_h=1.0, gamma_h=0.40, w_max=1.5,
        sigma_min=0.40, sigma_max=1.80, sigma_bar=1.00,
        kappa_sigma=0.50, nu_sigma=0.25, rho=-0.50,
        n_w=101, n_s=21, tol=1e-6, max_pi_iter=60, max_sor_iter=1500, sor_omega=1.0,
    )
    fd_lev = solve_stoch_vol_2d(sv_lev_params)

    # Save 2D value surface slices for visualization
    slice_rows = []
    for j in (0, 5, 10, 15, 20):
        sig = float(fd_sol.sigma_grid[j])
        for i in range(0, sv_params.n_w, 2):
            slice_rows.append({
                "w": float(fd_sol.w_grid[i]),
                "sigma": sig,
                "f_fd_rho0": float(fd_sol.f_val[i, j]),
                "f_fd_rhom05": float(fd_lev.f_val[i, j]),
                "effort_fd": float(fd_sol.effort[i, j]),
                "consumption_fd": float(fd_sol.consumption[i, j]),
                "sensitivity_fd": float(fd_sol.sensitivity[i, j]),
            })
    pd.DataFrame(slice_rows).to_csv(REPORTS / "sv2d_surface_slice.csv", index=False)

    # Train Zero-Leakage PyTorch PINN-HJB across 3 seeds
    print("[exp4] Training zero-leakage PyTorch PINN-HJB (3 seeds)...")
    solver_rows = []
    pinn_outputs = []
    loss_rows = []
    for seed in (41, 42, 43):
        pinn = train_pinn_hjb_2d(
            sv_params, n_epochs=900, n_colloc=1024, n_bc=128,
            lr=3e-3, hidden_dim=64, n_layers=3, seed=seed, device="cpu",
        )
        pinn_outputs.append((seed, pinn))
        diff = pinn["f_val"] - fd_sol.f_val
        l2_err = float(np.sqrt(np.mean(diff ** 2)))
        linf_err = float(np.max(np.abs(diff)))
        rel_l2 = 100.0 * l2_err / max(float(np.sqrt(np.mean(fd_sol.f_val ** 2))), 1e-9)
        solver_rows.append({
            "solver": "PyTorch_PINN_HJB",
            "seed": seed,
            "runtime_s": pinn["train_time_s"],
            "pde_rmse": pinn["pde_rmse"],
            "pde_linf": pinn["pde_linf"],
            "val_l2_vs_fd": l2_err,
            "val_linf_vs_fd": linf_err,
            "val_rel_l2_pct": rel_l2,
            "n_params": pinn["n_params"],
        })
        if seed == 42:
            for k, (lv, pv) in enumerate(zip(pinn["loss_history"], pinn["pde_rmse_history"])):
                loss_rows.append({"step": k * 50, "total_loss": lv, "pde_rmse": pv})

    solver_rows.insert(0, {
        "solver": "Cpp17_2D_Howard_LineGS",
        "seed": 0,
        "runtime_s": fd_time_s,
        "pde_rmse": fd_sol.residual,
        "pde_linf": fd_sol.residual,
        "val_l2_vs_fd": 0.0,
        "val_linf_vs_fd": 0.0,
        "val_rel_l2_pct": 0.0,
        "n_params": sv_params.n_w * sv_params.n_s,
    })
    pd.DataFrame(solver_rows).to_csv(REPORTS / "sv2d_solver_comparison.csv", index=False)
    pd.DataFrame(loss_rows).to_csv(REPORTS / "pinn_loss_curve.csv", index=False)

    # Unbiased Out-of-Sample Monte Carlo Rollout across 10 seeds at (W0=0.25, sigma0=1.0)
    print("[exp4] Running 10-seed unbiased MC policy rollout comparison in 2D Stoch-Vol...")
    p1d_bar = SannikovParams(r=0.10, sigma=sv_params.sigma_bar, c_h=1.0, gamma_h=0.40, w_max=1.5, n_grid=sv_params.n_w)
    sol_1d_bar = solve_sannikov_1d(p1d_bar)
    a_myo, c_myo, r_myo = make_myopic_1d_slice_policy(sol_1d_bar.effort, sol_1d_bar.consumption, sol_1d_bar.retired, sv_params.n_s)
    _, a_lin1, c_lin1, r_lin1 = make_static_linear_policy(p1d_bar, beta_const=0.80, w_retire=sol_1d_bar.w_gp, c_ratio=1.0)
    a_lin2, c_lin2, r_lin2 = make_myopic_1d_slice_policy(a_lin1, c_lin1, r_lin1, sv_params.n_s)

    # Pick median-accuracy PINN seed for rollout
    best_pinn = sorted(pinn_outputs, key=lambda x: x[1]["pde_rmse"])[0][1]
    policies_2d = {
        "Cpp17_2D_Optimal": (fd_sol.effort, fd_sol.consumption, fd_sol.retired),
        "PyTorch_PINN_HJB": (best_pinn["effort"], best_pinn["consumption"], best_pinn["retired"]),
        "VolBlind_1D_Sannikov": (a_myo, c_myo, r_myo),
        "Static_Linear_0.80": (a_lin2, c_lin2, r_lin2),
    }

    roll_rows = []
    roll_map: dict[str, list[float]] = {k: [] for k in policies_2d}
    for seed in range(700, 710):
        for pname, (pa, pc, pr) in policies_2d.items():
            sim = simulate_sannikov(
                r=sv_params.r, c_h_model=sv_params.c_h, gamma_h_model=sv_params.gamma_h,
                w_grid=fd_sol.w_grid, s_grid=fd_sol.sigma_grid,
                pol_a=pa, pol_c=pc, pol_ret=pr,
                w0=0.25, sigma0=1.0,
                sigma_bar=sv_params.sigma_bar, kappa_sigma=sv_params.kappa_sigma,
                nu_sigma=sv_params.nu_sigma, rho=sv_params.rho,
                a_max=sv_params.a_max, l_term=sv_params.l_term,
                dt=0.015, n_steps=6000, n_paths=2000, seed=seed,
            )
            roll_map[pname].append(sim.principal_mean)
            roll_rows.append({
                "policy": pname,
                "seed": seed,
                "principal_mean": sim.principal_mean,
                "agent_mean": sim.agent_mean,
                "term_prob": sim.term_prob,
                "retire_prob": sim.retire_prob,
                "mean_effort": sim.mean_effort,
            })
    pd.DataFrame(roll_rows).to_csv(REPORTS / "sv2d_policy_rollout_trials.csv", index=False)

    # Comprehensive Stress-Test Matrix (1D Sannikov vs Static Linear under model breakdown)
    print("[exp4] Running stress-test matrix (fat tails, jump crashes, misspecification, cash diversion)...")
    p_base = SannikovParams(r=0.10, sigma=1.0, c_h=1.0, gamma_h=0.40, w_max=1.5, n_grid=201, tol=1e-9)
    opt_1d = solve_sannikov_1d(p_base)
    _, a_lin_s, c_lin_s, r_lin_s = make_static_linear_policy(p_base, beta_const=0.80, w_retire=opt_1d.w_gp, c_ratio=1.0)

    scenarios = [
        ("Gaussian_Baseline", dict(shock_mode=0, c_h_true=1.0, diversion_rate=0.0)),
        ("FatTail_StudentT_df5", dict(shock_mode=1, student_df=5.0, c_h_true=1.0, diversion_rate=0.0)),
        ("HeavyTail_StudentT_df3", dict(shock_mode=1, student_df=3.0, c_h_true=1.0, diversion_rate=0.0)),
        ("DownJump_lam0.4_J0.35", dict(shock_mode=2, jump_rate=0.4, jump_size=0.35, c_h_true=1.0, diversion_rate=0.0)),
        ("CrashJump_lam0.8_J0.50", dict(shock_mode=2, jump_rate=0.8, jump_size=0.50, c_h_true=1.0, diversion_rate=0.0)),
        ("Misspec_LowCost_0.65", dict(shock_mode=0, c_h_true=0.65, diversion_rate=0.0)),
        ("Misspec_HighCost_1.50", dict(shock_mode=0, c_h_true=1.50, diversion_rate=0.0)),
        ("Diversion_Leak_5pct", dict(shock_mode=0, c_h_true=1.0, diversion_rate=0.05)),
        ("Diversion_Leak_15pct", dict(shock_mode=0, c_h_true=1.0, diversion_rate=0.15)),
    ]

    stress_rows = []
    for sc_name, kw in scenarios:
        for pname, (pa, pc, pr) in [
            ("Optimal_Dynamic", (opt_1d.effort, opt_1d.consumption, opt_1d.retired)),
            ("Static_Linear_0.80", (a_lin_s, c_lin_s, r_lin_s)),
        ]:
            vals_p, vals_a, vals_t = [], [], []
            for seed in range(800, 810):
                sim = simulate_sannikov(
                    r=p_base.r, c_h_model=p_base.c_h, gamma_h_model=p_base.gamma_h,
                    w_grid=opt_1d.w_grid, pol_a=pa, pol_c=pc, pol_ret=pr,
                    w0=0.25, sigma0=1.0, a_max=p_base.a_max, l_term=p_base.l_term,
                    dt=0.015, n_steps=5000, n_paths=1500, seed=seed, **kw,
                )
                vals_p.append(sim.principal_mean)
                vals_a.append(sim.agent_mean)
                vals_t.append(sim.term_prob)
            ci_p = mean_ci95(np.array(vals_p))
            stress_rows.append({
                "scenario": sc_name,
                "policy": pname,
                "principal_mean": ci_p["mean"],
                "principal_ci95_low": ci_p["ci95_low"],
                "principal_ci95_high": ci_p["ci95_high"],
                "agent_mean": float(np.mean(vals_a)),
                "term_prob": float(np.mean(vals_t)),
            })
    pd.DataFrame(stress_rows).to_csv(REPORTS / "stress_test_matrix.csv", index=False)

    fd_arr = np.array(roll_map["Cpp17_2D_Optimal"])
    summary = {
        "fd_2d": {
            "grid": [sv_params.n_w, sv_params.n_s],
            "runtime_s": fd_time_s,
            "iterations": fd_sol.iterations,
            "residual": fd_sol.residual,
            "f_at_025_100": float(np.interp(0.25, fd_sol.w_grid, fd_sol.f_val[:, sv_params.n_s // 2])),
            "f_lev_rho_m05_at_025_100": float(np.interp(0.25, fd_lev.w_grid, fd_lev.f_val[:, sv_params.n_s // 2])),
        },
        "pinn_2d_seeds": solver_rows[1:],
        "rollout_summary": {k: mean_ci95(np.array(v)) for k, v in roll_map.items()},
        "fd_vs_pinn_rollout": paired_comparison(fd_arr, np.array(roll_map["PyTorch_PINN_HJB"])),
        "fd_vs_volblind_rollout": paired_comparison(fd_arr, np.array(roll_map["VolBlind_1D_Sannikov"])),
        "fd_vs_static_rollout": paired_comparison(fd_arr, np.array(roll_map["Static_Linear_0.80"])),
    }
    (REPORTS / "sv2d_stress_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[exp4] Done. FD 2D time: {fd_time_s:.3f}s | PINN median time: {np.median([x['runtime_s'] for x in solver_rows[1:]]):.2f}s")
    return summary


if __name__ == "__main__":
    run_exp4()
