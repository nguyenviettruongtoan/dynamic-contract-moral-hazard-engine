"""Experiment 2: Multi-seed baseline comparison (vs tuned static linear, HM, equity, fixed) and ablation study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dynamic_contract import SannikovParams, simulate_sannikov, solve_sannikov_1d
from dynamic_contract.baselines import (
    make_fixed_salary_policy,
    make_high_powered_equity_policy,
    make_static_linear_policy,
)
from dynamic_contract.stats import mean_ci95, paired_comparison

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _tune_static_linear(params: SannikovParams, w0: float, w_gp: float) -> tuple[float, float]:
    """Grid-search the strongest constant-delta static linear baseline (beta_const, c_ratio)."""
    w_grid = np.linspace(0.0, params.w_max, params.n_grid)
    best_val = -np.inf
    best_cfg = (0.5, 1.0)
    for beta in np.linspace(0.42, 1.45, 12):
        for c_ratio in (0.85, 1.00, 1.15):
            _, a, c, ret = make_static_linear_policy(params, beta_const=float(beta), w_retire=w_gp, c_ratio=c_ratio)
            sim = simulate_sannikov(
                params.r, params.c_h, params.gamma_h, w_grid, a, c, ret,
                w0=w0, sigma0=params.sigma, a_max=params.a_max, l_term=params.l_term,
                dt=0.02, n_steps=3500, n_paths=1000, seed=999,
            )
            if sim.principal_mean > best_val:
                best_val = sim.principal_mean
                best_cfg = (float(beta), float(c_ratio))
    return best_cfg


def run_exp2() -> dict:
    REPORTS.mkdir(parents=True, exist_ok=True)
    print("[exp2] Running multi-seed baseline comparison across 3 volatility regimes...")
    w0 = 0.25
    seeds = list(range(300, 312))  # 12 independent seeds
    regimes = [("low_vol", 0.25), ("mid_vol", 1.00), ("high_vol", 1.50)]

    trial_rows = []
    summary_rows = []
    stat_rows = []

    for rname, sigma in regimes:
        p = SannikovParams(r=0.10, sigma=sigma, c_h=1.0, gamma_h=0.40, w_max=1.5, n_grid=201, tol=1e-9)
        opt = solve_sannikov_1d(p)
        beta_best, cr_best = _tune_static_linear(p, w0=w0, w_gp=opt.w_gp)

        # HM-equivalent static slope (annuity CARA approx around w0: gamma_eff ~ 1/(2*sqrt(c0)) ~ 1/(2*w0))
        gamma_eff = 1.0 / max(2.0 * w0, 0.2)
        beta_hm = float(np.clip(1.0 / (1.0 + p.r * gamma_eff * p.c_h * (sigma ** 2)), p.gamma_h, 1.4))

        policies = {
            "Optimal_Dynamic_Sannikov": (opt.effort, opt.consumption, opt.retired),
            "Tuned_Static_Linear": make_static_linear_policy(p, beta_best, w_retire=opt.w_gp, c_ratio=cr_best)[1:],
            "HM_Equivalent_Linear": make_static_linear_policy(p, beta_hm, w_retire=opt.w_gp, c_ratio=1.0)[1:],
            "High_Powered_Equity": make_high_powered_equity_policy(p, w_retire=opt.w_gp)[1:],
            "Fixed_Salary_NoIncentive": make_fixed_salary_policy(p, w_retire=opt.w_gp)[1:],
        }

        per_policy: dict[str, list[float]] = {k: [] for k in policies}
        for seed in seeds:
            for pname, (pa, pc, pr) in policies.items():
                sim = simulate_sannikov(
                    p.r, p.c_h, p.gamma_h, opt.w_grid, pa, pc, pr,
                    w0=w0, sigma0=sigma, a_max=p.a_max, l_term=p.l_term,
                    dt=0.015, n_steps=6000, n_paths=2000, seed=seed,
                )
                per_policy[pname].append(sim.principal_mean)
                trial_rows.append({
                    "regime": rname,
                    "sigma": sigma,
                    "seed": seed,
                    "policy": pname,
                    "principal_mean": sim.principal_mean,
                    "agent_mean": sim.agent_mean,
                    "term_prob": sim.term_prob,
                    "retire_prob": sim.retire_prob,
                    "mean_stop_time": sim.mean_stop_time,
                    "mean_effort": sim.mean_effort,
                    "mean_sensitivity": sim.mean_sensitivity,
                })

        for pname, vals in per_policy.items():
            ci = mean_ci95(np.array(vals), seed=42)
            summary_rows.append({
                "regime": rname,
                "sigma": sigma,
                "policy": pname,
                "tuned_beta": beta_best if pname == "Tuned_Static_Linear" else (beta_hm if pname == "HM_Equivalent_Linear" else np.nan),
                **ci,
            })

        opt_arr = np.array(per_policy["Optimal_Dynamic_Sannikov"])
        for pname, vals in per_policy.items():
            if pname == "Optimal_Dynamic_Sannikov":
                continue
            pc = paired_comparison(opt_arr, np.array(vals))
            stat_rows.append({
                "regime": rname,
                "sigma": sigma,
                "comparator": pname,
                **pc,
            })

    pd.DataFrame(trial_rows).to_csv(REPORTS / "baseline_comparison_trials.csv", index=False)
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(REPORTS / "baseline_comparison_summary.csv", index=False)
    df_stat = pd.DataFrame(stat_rows)
    df_stat.to_csv(REPORTS / "baseline_stat_tests.csv", index=False)

    print("[exp2] Running structural ablation study (r, c_h, gamma_h, L_term)...")
    ablation_rows = []
    sweeps = [
        ("discount_r", [(0.05, 1.0, 0.40, 0.0), (0.10, 1.0, 0.40, 0.0), (0.20, 1.0, 0.40, 0.0), (0.35, 1.0, 0.40, 0.0)]),
        ("quad_cost_ch", [(0.10, 0.60, 0.40, 0.0), (0.10, 1.00, 0.40, 0.0), (0.10, 1.50, 0.40, 0.0), (0.10, 2.20, 0.40, 0.0)]),
        ("lin_cost_gammah", [(0.10, 1.0, 0.00, 0.0), (0.10, 1.0, 0.25, 0.0), (0.10, 1.0, 0.40, 0.0), (0.10, 1.0, 0.65, 0.0)]),
        ("liquidation_L", [(0.10, 1.0, 0.40, 0.00), (0.10, 1.0, 0.40, 0.10), (0.10, 1.0, 0.40, 0.20), (0.10, 1.0, 0.40, 0.30)]),
    ]
    for factor, cfgs in sweeps:
        for r_v, ch_v, gh_v, l_v in cfgs:
            p = SannikovParams(r=r_v, sigma=1.0, c_h=ch_v, gamma_h=gh_v, l_term=l_v, w_max=1.5, n_grid=251, tol=1e-9)
            s = solve_sannikov_1d(p)
            f_sb = float(np.interp(w0, s.w_grid, s.f_val))
            f_fb = float(np.interp(w0, s.w_grid, s.f_fb))
            ablation_rows.append({
                "factor": factor,
                "r": r_v,
                "c_h": ch_v,
                "gamma_h": gh_v,
                "l_term": l_v,
                "f_sb_at_025": f_sb,
                "f_fb_at_025": f_fb,
                "agency_gap": f_fb - f_sb,
                "efficiency_pct": 100.0 * f_sb / max(f_fb, 1e-9),
                "w_gp": s.w_gp,
                "mean_effort_active": float(np.mean(s.effort[s.retired == 0])),
                "residual": s.residual,
            })
    pd.DataFrame(ablation_rows).to_csv(REPORTS / "ablation_matrix.csv", index=False)

    # Extract key honest comparison numbers vs Tuned Static Linear
    vs_tuned = {}
    for _, row in df_stat[df_stat["comparator"] == "Tuned_Static_Linear"].iterrows():
        vs_tuned[row["regime"]] = {
            "mean_diff": float(row["mean_diff"]),
            "ci95_low": float(row["ci95_low"]),
            "ci95_high": float(row["ci95_high"]),
            "t_pvalue": float(row["t_pvalue"]),
            "wilcoxon_pvalue": float(row["wilcoxon_pvalue"]),
            "cohens_dz": float(row["cohens_dz"]),
        }

    summary = {
        "n_seeds": len(seeds),
        "w0": w0,
        "vs_tuned_static_linear": vs_tuned,
    }
    (REPORTS / "baselines_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[exp2] Done. Optimal vs Tuned Static Linear:", json.dumps(vs_tuned))
    return summary


if __name__ == "__main__":
    run_exp2()
