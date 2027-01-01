# dynamic-contract-moral-hazard-engine

[![CI](https://github.com/nguyenviettruongtoan/dynamic-contract-moral-hazard-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenviettruongtoan/dynamic-contract-moral-hazard-engine/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/Core-C%2B%2B17%20(-O3%20%2F%20W4%20WX)-2563EB.svg)](src/dynamic_contract/cpp/contract_core.cpp)
[![PyTorch](https://img.shields.io/badge/ML-PyTorch%20PINN--HJB-7C3AED.svg)](src/dynamic_contract/neural_hjb.py)

A Q1/Q2-grade **Continuous-Time Dynamic Contract Theory & Moral Hazard** research engine combining a warning-free **native C++17 numerical kernel** (zero-copy `ctypes` NumPy bridge), exact **analytical verification theorems**, **DeMarzo–Sannikov (2006) corporate security design**, **Structural SMM recovery**, and a strictly **zero-leakage PyTorch Physics-Informed Neural HJB (PINN-HJB)** benchmark on a 2D stochastic-volatility extension.

---

## Key Verified Results (100% Live Experiment Outputs)

- **Native C++17 Speedup & Parity:** Up to **567.3× faster** than pure Python (`Sannikov 1D Howard PI`, $N=601$: `20.3 ms` vs `11.53 s`), with max parity error **`5.02e-13`** (DS06 RK4 shooting ×20: **`72.0×`**, diff **`0.00e+00`**).
- **DeMarzo–Sannikov (2006) Security Equivalence:** Free-boundary shooting residual **`9.03e-13`** ($W^*=0.7327$, credit limit $C=1.8317$); 10-seed Monte Carlo security implementation matches theory (`3.0621` vs `3.0528`, 95% CI `[3.0506, 3.0736]`) with pathwise error **`max |W_t − λ M_t| = 1.56e-13`**.
- **Sannikov (2008) 1D HJB-VI:** Converges in **27 iterations** (`residual = 1.79e-13`, $W_{\text{gp}}=0.960$). At $W_0=0.25$, 10-seed MC rollout (`0.0755`, 95% CI `[0.0733, 0.0776]`) matches theory (`0.0735`) with promise-keeping utility `0.2506`.
- **12-Seed Baseline Comparison:** Optimal Dynamic beats Tuned Static Linear across all 3 volatility regimes—largest edge at **low volatility** (`+0.0514`, $p=1.67\times10^{-16}$, $d_z=22.80$), compressing at **high volatility** (`+0.0053`, $p=2.67\times10^{-4}$, $d_z=1.52$).
- **2D Stochastic Volatility (`101 × 21`):** Native C++17 **Alternating Line-Gauss-Seidel Howard PI** solves in **`0.438 s`** (`residual = 6.87e-08`), quantifying leverage-effect value loss (`ρ = -0.5`: `0.0531` vs `ρ = 0`: `0.0641`, `-17.2%`). In 10-seed out-of-sample MC rollout, C++17 2D Optimal (**`0.0737`**) beats Vol-Blind 1D (**`0.0682`**, $p=8.75\times10^{-5}$), Static Linear (**`0.0462`**, $p=1.11\times10^{-9}$), and zero-leakage PyTorch PINN-HJB (**`0.0093`**, `18.1 s`, `9.0%` rel-$L_2$ value error).
- **Honest Limitations:** Zero-leakage PINN-HJB derivative error near the sharp retirement kink severely hurts realized control payoffs vs monotone FD in 2D; omitting $\beta_t$ delta moments in SMM increases $\gamma_h$ and $\sigma$ RMSE but is underpowered on total $L_1$ error at $n=10$ seeds ($p=0.275$); optimal Brownian contracts terminate more frequently than static linear under crash jumps and underestimated effort cost.

---

## Visual Overview

| Theorems & Free Boundaries | Baselines, Ablations & C++17 Scaling |
|---|---|
| ![Theorems](reports/figures/fig1_theorems_ds06_sannikov.png) | ![Baselines](reports/figures/fig2_baselines_ablation_cpp.png) |

| Structural SMM Identification | 2D Stoch-Vol, PINN-HJB & Stress Tests |
|---|---|
| ![SMM](reports/figures/fig3_smm_identification.png) | ![StochVol](reports/figures/fig4_stochvol_pinn_stress.png) |

Interactive Plotly dashboard (no server required, `24.6 KB`): open [`dashboard/index.html`](dashboard/index.html). Full technical write-up: [`PAPER.md`](PAPER.md).

---

## Repository Structure

```text
dynamic-contract-moral-hazard-engine/
├── .github/workflows/ci.yml      # Ubuntu CI: g++ -O3 -Werror build, pytest, dashboard check
├── build_cpp.py                  # Cross-platform MSVC / GCC / Clang C++17 builder
├── Dockerfile                    # Reproducible containerized build & test image
├── PAPER.md                      # Full Q1/Q2-style technical paper
├── dashboard/index.html          # Interactive Plotly CDN research dashboard (< 300 KB)
├── src/dynamic_contract/
│   ├── cpp/contract_core.cpp     # Native C++17: DS06 RK4, 1D Howard PI, 2D Line-GS, MC engine
│   ├── _cpp_bridge.py            # Zero-copy ctypes NumPy bridge
│   ├── analytical.py             # HM(1987), First-Best cubic bisection, DS(2006) terms
│   ├── baselines.py              # Static linear, fixed salary, equity, vol-blind 1D
│   ├── neural_hjb.py             # Zero-leakage PyTorch PINN-HJB (AST-audited)
│   ├── smm.py                    # Structural SMM parameter recovery
│   ├── solvers.py / solvers_py.py# Unified facade & pure-Python parity reference
│   └── stats.py                  # Bootstrap 95% CIs, paired t / Wilcoxon, Cohen's d_z
├── experiments/                  # Reproducible Exp 1–4, artifact renderer & DOCX builder
├── tests/                        # Theorems, C++17 parity, AST zero-leakage, SMM, artifacts
└── reports/                      # Committed lightweight CSV/JSON results & PNG figures
```

---

## Quickstart

```bash
# 1. Install package (editable) with PyTorch & pytest
pip install -e ".[test]"
pip install torch  # optional for PINN-HJB benchmark

# 2. Compile native C++17 shared library
python build_cpp.py

# 3. Verify all mathematical theorems, C++17 parity, zero-leakage audit & artifacts
python -m pytest -v

# 4. Reproduce all experiments, figures & Plotly dashboard
python -m experiments.run_all
```

### Docker

```bash
docker build -t dynamic-contract-engine .
docker run --rm dynamic-contract-engine
```

---

## Author & License

- **Author:** Nguyễn Viết Trường Toàn (`nvttlearncode`) — Data Science Engineer @ HUIT
- **License:** MIT License (`LICENSE`)
