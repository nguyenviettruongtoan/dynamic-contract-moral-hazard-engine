# Continuous-Time Dynamic Contract Theory and Moral Hazard: Native C++17 Free-Boundary HJB-VI Solvers, Optimal Security Design, Structural SMM Recovery, and Zero-Leakage Neural PDE Benchmarks

**Author:** Nguyễn Viết Trường Toàn (`nvttlearncode`) — Data Science Engineer, Ho Chi Minh City University of Industry and Trade (HUIT)  
**Repository:** `dynamic-contract-moral-hazard-engine`  
**Artifact Policy:** Every numerical metric, table, confidence interval, and p-value in this paper is reproduced verbatim from deterministic experiment outputs committed under `reports/`.

---

## Abstract

Continuous-time principal–agent contracting under moral hazard links stochastic control, corporate finance security design, and structural econometrics, yet numerical solutions remain challenging because of free-boundary super-contact/smooth-pasting conditions, sharp retirement kinks, and two-dimensional state coupling. We present **`dynamic-contract-moral-hazard-engine`**, an end-to-end research and systems suite built on a warning-free native **C++17** kernel (`-std=c++17 -O3 -Wall -Wextra -Werror` / MSVC `/W4 /WX`) bridged via zero-copy `ctypes` NumPy pointers. The engine unifies four pillars: (i) exact **Holmström–Milgrom (1987)** CARA-Normal benchmarks; (ii) **DeMarzo–Sannikov (2006)** free-boundary ODE backward shooting with exact corporate-security implementation equivalence (`max |W_t − λ M_t| = 1.56 × 10⁻¹³`); (iii) **Sannikov (2008)** 1D upwind M-matrix Howard Policy Iteration achieving up to **567.3× speedup** over pure Python (`max |ΔF| ≤ 5.02 × 10⁻¹³`); and (iv) a **2D stochastic-volatility extension** solved in **0.438 s** (`residual = 6.87 × 10⁻⁸`) via **Alternating Line-Gauss-Seidel Howard PI**, benchmarked against a strictly zero-leakage **PyTorch Physics-Informed Neural HJB (PINN-HJB)**. Out-of-sample multi-seed Monte Carlo experiments reveal three sharp findings: (1) dynamic contracting delivers its largest advantage over tuned static linear contracts at *low* volatility (`+0.0514`, `d_z = 22.80`) while compressing toward flat linear pay at high volatility (`+0.0053`, `d_z = 1.52`); (2) in 2D stochastic volatility, the volatility-aware C++17 policy significantly outperforms both a volatility-blind 1D policy (`+0.0055`, `p = 8.75 × 10⁻⁵`) and static linear pay (`+0.0275`, `p = 1.11 × 10⁻⁹`); and (3) **honestly**, zero-leakage PINN-HJB attains reasonable value accuracy (`9.0%` relative $L_2$) yet degrades sharply in realized policy rollout (`0.0093` vs `0.0737`) due to derivative noise near the retirement obstacle—highlighting where classical monotone PDE solvers still dominate deep PDE surrogates.

---

## 1. Mathematical Formulation

### 1.1 Holmström–Milgrom (1987) CARA-Normal Benchmark
With cash flow $dY_t = a_t\,dt + \sigma\,dB_t$, effort cost $h(a) = \frac{c}{2}a^2$, and agent CARA utility $u(w) = -\exp(-\gamma w)$ over horizon $T$, the optimal linear contract $W_T = \alpha + \beta Y_T$ satisfies the closed-form sharing rule:
$$\beta^*_{\text{HM}} = \frac{1}{1 + \gamma c \sigma^2}, \qquad a^*_{\text{HM}} = \frac{\beta^*_{\text{HM}}}{c}, \qquad \Pi^{\text{FB}} - \Pi^{\text{SB}} = \frac{T}{2c}\cdot\frac{\gamma c \sigma^2}{1 + \gamma c \sigma^2}.$$

### 1.2 DeMarzo–Sannikov (2006) Risk-Neutral Limited-Liability Security Design
Both parties are risk-neutral with discount rates $\gamma > r > 0$. Cash-flow diversion yields private benefit fraction $\lambda \in (0,1)$, binding the incentive-compatibility slope at $\beta_t = \lambda$. Principal value $F(W)$ solves the free-boundary ODE on $[0, W^*]$:
$$\frac{1}{2}\lambda^2\sigma^2 F''(W) + \gamma W F'(W) - r F(W) + \mu = 0,$$
subject to termination $F(0) = L$, smooth-pasting $F'(W^*) = -1$, and super-contact $F''(W^*) = 0$. Evaluating the ODE at $W^*$ yields the exact initial condition $F(W^*) = (\mu - \gamma W^*)/r$. By maximum-principle differentiation, $\partial F(0;W^*)/\partial W^* < 0$ globally on $W^* > 0$, guaranteeing unique bracketed bisection convergence with fourth-order Runge–Kutta (RK4) backward shooting.

By Proposition 2 of DeMarzo–Sannikov (2006), the abstract contract maps pathwise identically to corporate securities: perpetual debt with coupon $\mu$, inside equity fraction $\lambda$, outside equity fraction $1-\lambda$, and a credit line/cash reserve $M_t = W_t / \lambda$ capped at $C = W^*/\lambda$ accruing interest $\gamma$.

### 1.3 Sannikov (2008) Risk-Averse Continuous-Time Moral Hazard
An agent with utility flow $u(c_t) - h(a_t)$, where $u(c) = \sqrt{c}$ and $h(a) = \gamma_h a + \frac{1}{2} c_h a^2$ ($\gamma_h \ge 0, c_h > 0$), shares common discount rate $r > 0$ with a risk-neutral principal. Using annuity promised utility $W_t = r\,\mathbb{E}_t\left[\int_t^\infty e^{-r(s-t)}(u(c_s)-h(a_s))\,ds\right]$, promise-keeping and incentive compatibility yield:
$$dW_t = r\bigl(W_t - \sqrt{c_t} + h(a_t)\bigr)\,dt + r h'(a_t)\bigl(dY_t - a_t\,dt\bigr).$$
The annuity principal value function $F(W)$ satisfies the Hamilton–Jacobi–Bellman Variational Inequality (HJB-VI):
$$F(W) = \max\Bigl\{ F_0(W),\; \max_{a \in [0, a_{\max}],\, c \in [0, c_{\max}]} \bigl[ a - c + F'(W)(W - \sqrt{c} + h(a)) + \tfrac{1}{2} r \sigma^2 (h'(a))^2 F''(W) \bigr] \Bigr\},$$
with termination $F(0) = L_{\text{term}}$ and absorbing retirement obstacle $F_0(W) = -W^2$. First-best benchmark ($a^{\text{FB}}, c^{\text{FB}}$) solves $\max_a \{a - (W + h(a))^2\}$ to machine precision via exact bisection.

### 1.4 Two-Dimensional Stochastic-Volatility Extension
Allowing cash-flow volatility $\sigma_t$ to evolve as a reflected Ornstein–Uhlenbeck process $d\sigma_t = \kappa_\sigma(\bar\sigma - \sigma_t)\,dt + \nu_\sigma\,dZ_t$ with $d\langle B, Z\rangle_t = \rho\,dt$ yields the coupled 2D elliptic HJB-VI:
$$F(W,\sigma) = \max\Bigl\{ -W^2,\; \max_{a,c}\bigl[ a - c + \mu_W F_W + \tfrac{\kappa_\sigma(\bar\sigma-\sigma)}{r} F_\sigma + \tfrac{1}{2}r\sigma^2 (h'(a))^2 F_{WW} + \tfrac{\nu_\sigma^2}{2r} F_{\sigma\sigma} + \rho\sigma h'(a)\nu_\sigma F_{W\sigma} \bigr] \Bigr\},$$
with homogeneous Neumann reflection $\partial F/\partial\sigma = 0$ at $\sigma_{\min}, \sigma_{\max}$.

---

## 2. Numerical Architecture & Zero-Leakage Design

- **Upwind M-Matrix Discretization (1D & 2D):** At every node, both forward ($\mu_W \ge 0$) and backward ($\mu_W < 0$) upwind slopes are tested analytically against the closed-form consumption rule $\sqrt{c^*} = \text{clip}(-\tfrac{1}{2}F_W, 0, \sqrt{c_{\max}})$ and effort FOC candidates (plus a 24-point safeguard scan). Every active row forms a strictly diagonally dominant M-matrix with diagonal $\ge 1$.
- **1D Solver:** $O(N)$ Thomas tridiagonal solve inside Howard Policy Iteration.
- **2D Solver (Alternating Line-Gauss-Seidel):** Point-SOR with loose inner tolerances previously caused transient convexity spikes (`f_WW > 0`) near the sharp retirement kink. Replacing point-SOR with **Alternating Line-Gauss-Seidel** (exact Thomas tridiagonal sweeps along $W$ followed by exact sweeps along $\sigma$, tight inner tolerance $\min(0.05\,\text{tol}, 10^{-9})$) eliminated instability entirely, converging in **18 outer iterations (0.438 s)** with `residual = 6.87 × 10⁻⁸` and strict concavity (`max F_WW = -0.760`).
- **Zero-Leakage PyTorch PINN-HJB:** `src/dynamic_contract/neural_hjb.py` is audited by an automated AST test (`tests/test_no_leakage_pinn.py`) ensuring zero imports or supervision from FD solvers. An 8,577-parameter `Tanh` MLP with hard boundary ansatz $F_\theta(0,\sigma) = L_{\text{term}}$ minimizes HJB-VI residual, obstacle penalty, interior concavity regularizer, Neumann boundary penalty, and top Dirichlet condition using AdamW + cosine annealing over independent random collocation points.

---

## 3. Empirical Results

### 3.1 Analytical Verification & Native C++17 Scaling
- **DeMarzo–Sannikov (2006)** ($r=0.05, \gamma=0.08, \mu=0.20, \sigma=0.25, \lambda=0.40, L=1.50$):
  - Payout boundary $W^* = 0.7327$, credit-line limit $C = 1.8317$, boundary residual $|F(0)-L| = 9.03 \times 10^{-13}$.
  - At $W_0 = 0.3663$, theoretical value $F(W_0) = 3.0528$ falls inside the 10-seed Monte Carlo security-implementation 95% CI **`[3.0506, 3.0736]`** (mean `3.0621`); agent promised utility `0.3686` (`95% CI [0.3652, 0.3719]`); pathwise equivalence error **`max |W_t − λ M_t| = 1.56 × 10⁻¹³`**.
- **Sannikov (2008) 1D** ($r=0.10, \sigma=1.00, c_h=1.0, \gamma_h=0.40$):
  - Golden parachute $W_{\text{gp}} = 0.960$, converged in **27 iterations** (`residual = 1.79 × 10⁻¹³`).
  - At $W_0 = 0.25$, First-Best $F^{\text{FB}} = 0.1696$, Second-Best $F^{\text{SB}} = 0.0735$ (`43.3%` efficiency), 10-seed MC rollout mean **`0.0755` (`95% CI [0.0733, 0.0776]`)**, promise-keeping utility **`0.2506` (`95% CI [0.2492, 0.2521]`)**, termination rate `25.1%`, retirement rate `49.3%`.
  - Noise sweep ($\sigma: 0.20 \to 2.00$): efficiency falls monotonically from **`99.2%`** ($W_{\text{gp}}=1.195$) to **`-33.8%`** ($W_{\text{gp}}=0.445$).

| Kernel | Grid $N$ | C++17 (ms) | Python (ms) | Speedup | Max $|\Delta|$ vs Python |
|---|---:|---:|---:|---:|---:|
| DS06 RK4 Shooting (×20) | 251 | 46.01 | 3,311.86 | **72.0×** | `0.00e+00` |
| Sannikov 1D Howard PI | 101 | 4.41 | 543.54 | **123.4×** | `2.72e-15` |
| Sannikov 1D Howard PI | 201 | 9.72 | 1,587.93 | **163.4×** | `1.96e-14` |
| Sannikov 1D Howard PI | 401 | 13.55 | 5,468.95 | **403.7×** | `1.86e-13` |
| Sannikov 1D Howard PI | 601 | 20.33 | 11,532.88 | **567.3×** | `5.02e-13` |

### 3.2 Multi-Seed Baseline Comparison (12 Seeds, 2,000 Paths Each)

| Volatility Regime | Optimal Dynamic | Tuned Static Linear | HM Linear | High-Powered Equity | Fixed Salary | $\Delta F$ vs Tuned Static (95% CI, $p$-value, $d_z$) |
|---|---:|---:|---:|---:|---:|---|
| Low ($\sigma=0.25$) | **0.1677** | 0.1164 | 0.0600 | -0.0709 | -0.0625 | **`+0.0514`** (`[+0.0499, +0.0528]`, $1.67\times10^{-16}$, `22.80`) |
| Mid ($\sigma=1.00$) | **0.0776** | 0.0563 | 0.0513 | -0.0459 | -0.0625 | **`+0.0213`** (`[+0.0186, +0.0240]`, $2.42\times10^{-9}$, `5.01`) |
| High ($\sigma=1.50$) | **-0.0094** | -0.0147 | -0.0154 | -0.0700 | -0.0625 | **`+0.0053`** (`[+0.0031, +0.0075]`, $2.67\times10^{-4}$, `1.52`) |

Notably, aggressive constant equity (`High_Powered_Equity`) *underperforms* even a zero-incentive fixed wage in both low and high volatility regimes due to excess effort-cost and risk-induced premature exit. Moreover, dynamic contracting's edge over tuned static linear pay is **largest at low volatility** and **smallest at high volatility**—where high noise forces the optimal dynamic contract itself to flatten sensitivity toward retirement.

### 3.3 Structural SMM Parameter Recovery & Identification Ablation (10 Independent DGP Seeds)
True DGP: $(c_h, \sigma, \gamma_h) = (1.00, 1.00, 0.40)$. Separate simulation seeds prevent inverse crime.

| Moment Set | $\hat{c}_h$ (RMSE) | $\hat{\sigma}$ (RMSE) | $\hat{\gamma}_h$ (RMSE) | Mean Total $L_1$ Err |
|---|---|---|---|---:|
| Full 7 Moments (incl. $\beta_t$ mean, std) | 1.153 (`0.312`) | 1.019 (`0.182`) | 0.391 (`0.024`) | **0.448** |
| Restricted 5 Moments (no $\beta_t$ delta) | 1.146 (`0.302`) | 0.986 (`0.201`) | 0.405 (`0.034`) | 0.487 |

Omitting pay-performance delta moments worsens $\gamma_h$ RMSE (`0.024 → 0.034`, `+39%`) and $\sigma$ RMSE (`0.182 → 0.201`, `+10%`), though total $L_1$ error difference (`+0.039`, `95% CI [-0.037, +0.114]`, paired $t$-test `p = 0.275`, Wilcoxon `p = 0.160`) is **not statistically significant at $n=10$ panel seeds**—an honest statistical-power finding.

### 3.4 2D Stochastic Volatility: C++17 Alternating Line-GS vs Zero-Leakage PyTorch PINN-HJB
On $(W, \sigma) \in [0, 1.5] \times [0.4, 1.8]$ ($101 \times 21$ grid, $\bar\sigma=1.0, \kappa_\sigma=0.5, \nu_\sigma=0.25$):
- **Leverage effect ($\rho = -0.5$ vs $\rho = 0$):** Negative cash-flow / volatility correlation cuts principal value at $(0.25, 1.0)$ from **`0.0641`** to **`0.0531`** (`-17.2%`), quantifying crisis-state agency amplification.
- **Solver Comparison (3 PINN seeds):** C++17 Alternating Line-GS solves in **`0.438 s`** (`residual = 6.87 × 10⁻⁸`) vs PyTorch PINN-HJB median **`18.13 s`** (`41×` slower; `PDE RMSE = 0.203–0.206`, `val rel L2 = 8.90%–9.30%`, `L_inf = 0.217–0.223`).
- **Out-of-Sample 2D Monte Carlo Rollout (10 seeds × 2,000 paths):**
  - `Cpp17_2D_Optimal`: **`0.0737`** (`95% CI [0.0716, 0.0757]`)
  - `VolBlind_1D_Sannikov`: **`0.0682`** (`95% CI [0.0658, 0.0706]`; FD advantage `+0.0055`, `p = 8.75 × 10⁻⁵`, `d_z = 2.12`)
  - `Static_Linear_0.80`: **`0.0462`** (`95% CI [0.0431, 0.0492]`; FD advantage `+0.0275`, `p = 1.11 × 10⁻⁹`, `d_z = 8.02`)
  - `PyTorch_PINN_HJB`: **`0.0093`** (`95% CI [0.0080, 0.0106]`; FD advantage `+0.0644`, `p = 3.11 × 10⁻¹⁴`, `d_z = 25.85`)

### 3.5 Stress Testing (9 Scenarios, 10 Seeds × 1,500 Paths)
Across Student-$t$ fat tails ($\nu \in \{5, 3\}$), compensated downward Poisson jumps ($\lambda_J=0.8, J=0.50$), effort-cost misspecification ($c_h^{\text{true}} \in \{0.65, 1.50\}$), and hidden cash diversion (`5%–15%`), the optimal dynamic contract maintains higher expected principal profit than `Static_Linear_0.80` in **all 9/9 scenarios** (e.g., CrashJump: `0.0569` vs `0.0368`; Diversion 15%: `0.0581` vs `0.0402`), yet exhibits **higher early-termination rates** (`31.1%` vs `19.8%` under CrashJump; `55.1%` vs `32.4%` under `c_h = 1.50`) because dynamic promise-keeping punishes downside shocks more aggressively than fixed-slope linear pay.

---

## 4. Honest Limitations & Negative Results

1. **PINN-HJB Policy Fragility:** Despite smooth ~9% relative $L_2$ value error without FD labels, deriving feedback controls $(a^*, c^*)$ from neural first/second derivatives $(F_W, F_{WW})$ amplifies errors near the free-boundary retirement kink, severely degrading simulated principal profit. Mesh-free neural HJB solvers should target high-dimensional ($d \ge 4$) regimes or use policy-regularized Sobolev/actor-critic training rather than replacing monotone FD solvers in 2D.
2. **SMM Power Limit at $n=10$:** Dropping $\beta_t$ delta moments worsened $\gamma_h$ and $\sigma$ RMSE, yet failed to reach $p < 0.05$ on total $L_1$ error across 10 seeds. Larger panel counts or optimal GMM weighting matrices are required for sharp asymptotic identification tests.
3. **Brownian Assumption Breakdown & Higher Termination Risk:** Under Poisson crash jumps or underestimated effort cost, optimal Brownian-calibrated contracts trigger substantially higher termination probabilities than static linear contracts.
4. **Literature-Calibrated Simulations (No Proprietary ExecuComp Data):** Parameters follow established corporate-finance theoretical calibrations (Sannikov 2008; DeMarzo–Sannikov 2006) rather than licensed commercial executive-compensation filings.

---

## 5. Reproducibility

```bash
python build_cpp.py
python -m pytest -v
python -m experiments.run_all
```

All figures are saved under `reports/figures/*.png` and the interactive Plotly dashboard (`24.6 KB`, `< 300 KB`) at `dashboard/index.html`.
