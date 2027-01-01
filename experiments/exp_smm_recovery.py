"""Experiment 3: Multi-seed Structural SMM parameter recovery & identification ablation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dynamic_contract import SannikovParams
from dynamic_contract.smm import extract_moments, fit_smm_trial
from dynamic_contract.stats import mean_ci95, paired_comparison

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def run_exp3() -> dict:
    REPORTS.mkdir(parents=True, exist_ok=True)
    print("[exp3] Running 10-seed SMM structural recovery (Full vs No-Delta identification ablation)...")

    true_ch = 1.00
    true_sigma = 1.00
    true_gh = 0.40
    base = SannikovParams(r=0.10, sigma=true_sigma, c_h=true_ch, gamma_h=true_gh, w_max=1.5, n_grid=161)

    rows = []
    seeds = list(range(500, 510))  # 10 independent DGP panel seeds (zero inverse crime!)
    for idx, dgp_seed in enumerate(seeds):
        sim_seed = 9000 + idx  # Independent CRN seed used by econometrician

        for mode, use_delta in [("full_7_moments", True), ("restricted_no_delta_5", False)]:
            target_m = extract_moments(
                true_ch, true_sigma, true_gh,
                base_params=base,
                w0=0.25,
                n_paths=2000,
                dt=0.025,
                n_steps=2400,
                seed=dgp_seed,
                include_delta_moments=use_delta,
            )
            fit = fit_smm_trial(
                target_m,
                base_params=base,
                w0=0.25,
                include_delta_moments=use_delta,
                sim_seed=sim_seed,
                n_paths=1000,
                maxiter=55,
            )
            err_ch = abs(fit["c_h_hat"] - true_ch)
            err_sig = abs(fit["sigma_hat"] - true_sigma)
            err_gh = abs(fit["gamma_h_hat"] - true_gh)
            rows.append({
                "mode": mode,
                "dgp_seed": dgp_seed,
                "c_h_true": true_ch,
                "sigma_true": true_sigma,
                "gamma_h_true": true_gh,
                **fit,
                "abs_err_ch": err_ch,
                "abs_err_sigma": err_sig,
                "abs_err_gh": err_gh,
                "total_l1_err": err_ch + err_sig + err_gh,
            })
        print(f"  [exp3] Completed seed {idx + 1}/{len(seeds)}")

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "smm_recovery_trials.csv", index=False)

    full = df[df["mode"] == "full_7_moments"]
    rest = df[df["mode"] == "restricted_no_delta_5"]

    summary = {
        "n_trials": len(seeds),
        "true_params": {"c_h": true_ch, "sigma": true_sigma, "gamma_h": true_gh},
        "full_7_moments": {
            "c_h_hat": mean_ci95(full["c_h_hat"].to_numpy()),
            "sigma_hat": mean_ci95(full["sigma_hat"].to_numpy()),
            "gamma_h_hat": mean_ci95(full["gamma_h_hat"].to_numpy()),
            "rmse_ch": float(np.sqrt(np.mean(full["abs_err_ch"] ** 2))),
            "rmse_sigma": float(np.sqrt(np.mean(full["abs_err_sigma"] ** 2))),
            "rmse_gh": float(np.sqrt(np.mean(full["abs_err_gh"] ** 2))),
            "total_l1_err": mean_ci95(full["total_l1_err"].to_numpy()),
        },
        "restricted_no_delta_5": {
            "c_h_hat": mean_ci95(rest["c_h_hat"].to_numpy()),
            "sigma_hat": mean_ci95(rest["sigma_hat"].to_numpy()),
            "gamma_h_hat": mean_ci95(rest["gamma_h_hat"].to_numpy()),
            "rmse_ch": float(np.sqrt(np.mean(rest["abs_err_ch"] ** 2))),
            "rmse_sigma": float(np.sqrt(np.mean(rest["abs_err_sigma"] ** 2))),
            "rmse_gh": float(np.sqrt(np.mean(rest["abs_err_gh"] ** 2))),
            "total_l1_err": mean_ci95(rest["total_l1_err"].to_numpy()),
        },
        "paired_delta_value_l1": paired_comparison(
            rest["total_l1_err"].to_numpy(), full["total_l1_err"].to_numpy()
        ),
    }
    (REPORTS / "smm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[exp3] Done. Full L1 err:", round(summary["full_7_moments"]["total_l1_err"]["mean"], 4),
          "| No-Delta L1 err:", round(summary["restricted_no_delta_5"]["total_l1_err"]["mean"], 4))
    return summary


if __name__ == "__main__":
    run_exp3()
