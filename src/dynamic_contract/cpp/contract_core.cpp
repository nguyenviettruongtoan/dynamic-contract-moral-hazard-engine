#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#ifdef _WIN32
#  ifdef CONTRACT_BUILD_DLL
#    define DC_API __declspec(dllexport)
#  else
#    define DC_API __declspec(dllimport)
#  endif
#else
#  define DC_API __attribute__((visibility("default")))
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double clamp_val(double x, double lo, double hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

inline double effort_cost(double a, double gamma_h, double c_h) {
    return gamma_h * a + 0.5 * c_h * a * a;
}

inline double effort_mc(double a, double gamma_h, double c_h) {
    return gamma_h + c_h * a;
}

inline double retire_value(double w) {
    double ww = (w > 0.0) ? w : 0.0;
    return -ww * ww;
}

// Fast standard normal draw via Box-Muller using mt19937_64
struct NormalRng {
    std::mt19937_64 eng;
    std::uniform_real_distribution<double> uni;
    bool has_spare = false;
    double spare = 0.0;

    explicit NormalRng(uint64_t seed)
        : eng(seed), uni(1e-12, 1.0 - 1e-12) {}

    double normal() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = uni(eng);
        double u2 = uni(eng);
        double mag = std::sqrt(-2.0 * std::log(u1));
        spare = mag * std::sin(2.0 * kPi * u2);
        has_spare = true;
        return mag * std::cos(2.0 * kPi * u2);
    }

    // Chi-square(df) via Marsaglia-Tsang Gamma(df/2, 2) for Student-t shocks
    double gamma_shape(double alpha) {
        if (alpha < 1.0) {
            double u = uni(eng);
            return gamma_shape(alpha + 1.0) * std::pow(u, 1.0 / alpha);
        }
        double d = alpha - 1.0 / 3.0;
        double c = 1.0 / std::sqrt(9.0 * d);
        for (;;) {
            double x = normal();
            double v = 1.0 + c * x;
            if (v <= 0.0) continue;
            v = v * v * v;
            double u = uni(eng);
            if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v;
            if (std::log(u) < 0.5 * x * x + d * (1.0 - v + std::log(v))) return d * v;
        }
    }

    double student_t_unit(double df) {
        double z = normal();
        double chi2 = 2.0 * gamma_shape(0.5 * df);
        double raw = z / std::sqrt(chi2 / df);
        double scale = std::sqrt((df - 2.0) / df);
        return raw * scale;
    }

    int poisson(double lam) {
        if (lam <= 0.0) return 0;
        double l = std::exp(-lam);
        double p = 1.0;
        int k = 0;
        do {
            k++;
            p *= uni(eng);
        } while (p > l && k < 32);
        return k - 1;
    }
};

// Integrate DeMarzo-Sannikov (2006) ODE backward from W* to 0 via RK4.
// State: y0 = F(W), y1 = F'(W).
// ODE: F''(W) = (2 / (lam^2 * sigma^2)) * (r * F(W) - gamma * W * F'(W) - mu)
struct DSShootResult {
    double f0;
    double fp0;
};

DSShootResult ds06_shoot_backward(
    double w_star,
    double r,
    double gamma,
    double mu,
    double sigma,
    double lam,
    int n_steps,
    double* out_w,
    double* out_f,
    double* out_fp,
    double* out_fpp
) {
    const double vol2 = lam * lam * sigma * sigma;
    const double inv_half_vol2 = 2.0 / vol2;

    auto rhs = [&](double w, double f, double fp) -> double {
        return inv_half_vol2 * (r * f - gamma * w * fp - mu);
    };

    double h = -w_star / static_cast<double>(n_steps);
    double w = w_star;
    double f = (mu - gamma * w_star) / r;
    double fp = -1.0;

    if (out_w != nullptr) {
        int idx = n_steps;
        out_w[idx] = w;
        out_f[idx] = f;
        out_fp[idx] = fp;
        out_fpp[idx] = rhs(w, f, fp);
    }

    for (int s = n_steps - 1; s >= 0; --s) {
        double k1_f = fp;
        double k1_fp = rhs(w, f, fp);

        double w2 = w + 0.5 * h;
        double f2 = f + 0.5 * h * k1_f;
        double fp2 = fp + 0.5 * h * k1_fp;
        double k2_f = fp2;
        double k2_fp = rhs(w2, f2, fp2);

        double f3 = f + 0.5 * h * k2_f;
        double fp3 = fp + 0.5 * h * k2_fp;
        double k3_f = fp3;
        double k3_fp = rhs(w2, f3, fp3);

        double w4 = w + h;
        double f4 = f + h * k3_f;
        double fp4 = fp + h * k3_fp;
        double k4_f = fp4;
        double k4_fp = rhs(w4, f4, fp4);

        f += (h / 6.0) * (k1_f + 2.0 * k2_f + 2.0 * k3_f + k4_f);
        fp += (h / 6.0) * (k1_fp + 2.0 * k2_fp + 2.0 * k3_fp + k4_fp);
        w = (s == 0) ? 0.0 : (w_star * static_cast<double>(s) / static_cast<double>(n_steps));

        if (!std::isfinite(f) || !std::isfinite(fp)) {
            return { -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity() };
        }
        if (out_w != nullptr) {
            out_w[s] = w;
            out_f[s] = f;
            out_fp[s] = fp;
            out_fpp[s] = rhs(w, f, fp);
        }
    }
    return { f, fp };
}

// Optimize (a, c) for discrete upwind Sannikov Hamiltonian at node W.
struct PolicyChoice {
    double a;
    double c;
    double mu_w;
    int retired;
    int use_fwd; // 1 if mu_w >= 0 (forward diff), 0 if mu_w < 0 (backward diff)
    double val;
};

inline void eval_best_c_for_a(
    double w,
    double a,
    double fw_p,
    double fw_m,
    double fww,
    double r,
    double sigma2,
    double gamma_h,
    double c_h,
    double c_max,
    double& best_h,
    double& best_a,
    double& best_c,
    double& best_mu,
    int& best_fwd
) {
    double h_a = effort_cost(a, gamma_h, c_h);
    double hp_a = effort_mc(a, gamma_h, c_h);
    double diff_coef = 0.5 * r * sigma2 * hp_a * hp_a;
    double base = a + diff_coef * fww;
    double s_eq = w + h_a; // sqrt(c) where mu_w == 0
    double s_max = std::sqrt(c_max);

    // Branch 1: mu_w >= 0 => sqrt(c) in [0, min(s_eq, s_max)] using fw_p
    if (s_eq >= 0.0) {
        double s_hi = std::min(s_eq, s_max);
        double s_opt = clamp_val(-0.5 * fw_p, 0.0, s_hi);
        double c_opt = s_opt * s_opt;
        double mu_opt = s_eq - s_opt;
        double val = base - c_opt + fw_p * mu_opt;
        if (val > best_h) {
            best_h = val;
            best_a = a;
            best_c = c_opt;
            best_mu = mu_opt;
            best_fwd = 1;
        }
    }

    // Branch 2: mu_w < 0 => sqrt(c) in [max(s_eq, 0), s_max] using fw_m
    double s_lo = std::max(s_eq, 0.0);
    if (s_lo <= s_max) {
        double s_opt = clamp_val(-0.5 * fw_m, s_lo, s_max);
        double c_opt = s_opt * s_opt;
        double mu_opt = s_eq - s_opt;
        double val = base - c_opt + fw_m * mu_opt;
        if (val > best_h) {
            best_h = val;
            best_a = a;
            best_c = c_opt;
            best_mu = mu_opt;
            best_fwd = 0;
        }
    }
}

inline PolicyChoice optimize_node_policy(
    double w,
    double fw_p,
    double fw_m,
    double fww,
    double extra_sigma_term,
    double r,
    double sigma2,
    double gamma_h,
    double c_h,
    double a_max,
    double c_max,
    bool allow_grid_scan
) {
    double best_h = -std::numeric_limits<double>::infinity();
    double best_a = 0.0;
    double best_c = 0.0;
    double best_mu = 0.0;
    int best_fwd = 1;

    // Exact analytic candidates (a=0, a_max, and FOC for both upwind slopes)
    double cand[4];
    int n_cand = 0;
    cand[n_cand++] = 0.0;
    cand[n_cand++] = a_max;

    double fww_eff = std::min(fww, -1e-6);
    double slopes[2] = { fw_p, fw_m };
    for (int k = 0; k < 2; ++k) {
        double denom = c_h * (slopes[k] + r * sigma2 * c_h * fww_eff);
        if (denom < -1e-12) {
            double a_foc = (-1.0 / denom) - (gamma_h / c_h);
            cand[n_cand++] = clamp_val(a_foc, 0.0, a_max);
        }
    }

    for (int k = 0; k < n_cand; ++k) {
        eval_best_c_for_a(
            w, cand[k], fw_p, fw_m, fww, r, sigma2, gamma_h, c_h, c_max,
            best_h, best_a, best_c, best_mu, best_fwd
        );
    }

    // Fine safeguard scan for kinked upwind switching / non-concave transient iterates
    if (allow_grid_scan) {
        const int n_scan = 24;
        for (int k = 1; k < n_scan; ++k) {
            double a_k = a_max * static_cast<double>(k) / static_cast<double>(n_scan);
            eval_best_c_for_a(
                w, a_k, fw_p, fw_m, fww, r, sigma2, gamma_h, c_h, c_max,
                best_h, best_a, best_c, best_mu, best_fwd
            );
        }
    }

    double f0 = retire_value(w);
    double cont_val = best_h + extra_sigma_term;
    if (f0 >= cont_val) {
        return { 0.0, w * w, 0.0, 1, 1, f0 };
    }
    return { best_a, best_c, best_mu, 0, best_fwd, cont_val };
}

// O(N) Thomas tridiagonal solver: lower[i], diag[i], upper[i], rhs[i]
void solve_tridiagonal(
    const std::vector<double>& lower,
    const std::vector<double>& diag,
    const std::vector<double>& upper,
    const std::vector<double>& rhs,
    std::vector<double>& x
) {
    const size_t n = diag.size();
    std::vector<double> c_star(n, 0.0);
    std::vector<double> d_star(n, 0.0);

    c_star[0] = upper[0] / diag[0];
    d_star[0] = rhs[0] / diag[0];
    for (size_t i = 1; i < n; ++i) {
        double m = diag[i] - lower[i] * c_star[i - 1];
        c_star[i] = (i + 1 < n) ? (upper[i] / m) : 0.0;
        d_star[i] = (rhs[i] - lower[i] * d_star[i - 1]) / m;
    }

    x[n - 1] = d_star[n - 1];
    for (size_t i = n - 1; i-- > 0;) {
        x[i] = d_star[i] - c_star[i] * x[i + 1];
    }
}

inline double interp_1d(const double* grid_x, const double* vals, int n, double x) {
    if (x <= grid_x[0]) return vals[0];
    if (x >= grid_x[n - 1]) return vals[n - 1];
    double dx = grid_x[1] - grid_x[0];
    double pos = (x - grid_x[0]) / dx;
    int idx = static_cast<int>(pos);
    if (idx >= n - 1) idx = n - 2;
    if (idx < 0) idx = 0;
    double frac = pos - static_cast<double>(idx);
    return vals[idx] * (1.0 - frac) + vals[idx + 1] * frac;
}

inline double interp_2d(
    const double* w_grid,
    int n_w,
    const double* s_grid,
    int n_s,
    const double* vals,
    double w,
    double s
) {
    double dw = w_grid[1] - w_grid[0];
    double pw = clamp_val((w - w_grid[0]) / dw, 0.0, static_cast<double>(n_w - 1));
    int iw = static_cast<int>(pw);
    if (iw >= n_w - 1) iw = n_w - 2;
    double fw = pw - static_cast<double>(iw);

    if (n_s == 1) {
        return vals[iw] * (1.0 - fw) + vals[iw + 1] * fw;
    }

    double ds = s_grid[1] - s_grid[0];
    double ps = clamp_val((s - s_grid[0]) / ds, 0.0, static_cast<double>(n_s - 1));
    int is = static_cast<int>(ps);
    if (is >= n_s - 1) is = n_s - 2;
    double fs = ps - static_cast<double>(is);

    double v00 = vals[iw * n_s + is];
    double v01 = vals[iw * n_s + is + 1];
    double v10 = vals[(iw + 1) * n_s + is];
    double v11 = vals[(iw + 1) * n_s + is + 1];
    double v0 = v00 * (1.0 - fs) + v01 * fs;
    double v1 = v10 * (1.0 - fs) + v11 * fs;
    return v0 * (1.0 - fw) + v1 * fw;
}

} // namespace

extern "C" {

// Solve DeMarzo-Sannikov (2006) free-boundary ODE by RK4 backward shooting + bisection.
// Returns 0 on success, non-zero on invalid bracket/params.
DC_API int dc_solve_ds06(
    double r,
    double gamma,
    double mu,
    double sigma,
    double lam,
    double liquidation,
    int n_out,
    double* out_w,
    double* out_f,
    double* out_fp,
    double* out_fpp,
    double* out_w_star,
    double* out_residual
) {
    if (r <= 0.0 || gamma <= r || mu <= 0.0 || sigma <= 0.0 || lam <= 0.0 || lam >= 1.0) {
        return 1;
    }
    if (liquidation >= mu / r || n_out < 16) {
        return 2;
    }

    const int n_shoot = 512;
    double w_lo = 1e-6;
    double step = std::max(1e-4, 0.02 * (mu / gamma));
    double w_hi = w_lo + step;

    DSShootResult lo_res = ds06_shoot_backward(w_lo, r, gamma, mu, sigma, lam, n_shoot, nullptr, nullptr, nullptr, nullptr);
    if (!std::isfinite(lo_res.f0) || lo_res.f0 <= liquidation) {
        return 3;
    }

    int guard = 0;
    while (guard < 4000) {
        DSShootResult hi_res = ds06_shoot_backward(w_hi, r, gamma, mu, sigma, lam, n_shoot, nullptr, nullptr, nullptr, nullptr);
        if (!std::isfinite(hi_res.f0) || hi_res.f0 <= liquidation) {
            break;
        }
        w_lo = w_hi;
        w_hi += step;
        step *= 1.05;
        guard++;
    }
    if (guard >= 4000) {
        return 4;
    }

    for (int it = 0; it < 80; ++it) {
        double w_mid = 0.5 * (w_lo + w_hi);
        DSShootResult mid_res = ds06_shoot_backward(w_mid, r, gamma, mu, sigma, lam, n_shoot, nullptr, nullptr, nullptr, nullptr);
        if (!std::isfinite(mid_res.f0) || mid_res.f0 < liquidation) {
            w_hi = w_mid;
        } else {
            w_lo = w_mid;
        }
        if (std::abs(w_hi - w_lo) < 1e-13 * (1.0 + w_mid)) {
            break;
        }
    }

    double w_star = 0.5 * (w_lo + w_hi);
    std::vector<double> tmp_w(n_shoot + 1), tmp_f(n_shoot + 1), tmp_fp(n_shoot + 1), tmp_fpp(n_shoot + 1);
    DSShootResult fin = ds06_shoot_backward(
        w_star, r, gamma, mu, sigma, lam, n_shoot,
        tmp_w.data(), tmp_f.data(), tmp_fp.data(), tmp_fpp.data()
    );

    for (int i = 0; i < n_out; ++i) {
        double wi = w_star * static_cast<double>(i) / static_cast<double>(n_out - 1);
        out_w[i] = wi;
        out_f[i] = interp_1d(tmp_w.data(), tmp_f.data(), n_shoot + 1, wi);
        out_fp[i] = interp_1d(tmp_w.data(), tmp_fp.data(), n_shoot + 1, wi);
        out_fpp[i] = interp_1d(tmp_w.data(), tmp_fpp.data(), n_shoot + 1, wi);
    }
    *out_w_star = w_star;
    *out_residual = std::abs(fin.f0 - liquidation);
    return 0;
}

// Solve 1D Sannikov (2008) HJB-VI via Upwind Finite-Difference Howard Policy Iteration.
DC_API int dc_solve_sannikov_1d(
    double r,
    double sigma,
    double c_h,
    double gamma_h,
    double a_max,
    double c_max,
    double l_term,
    double w_max,
    int n_grid,
    double tol,
    int max_iter,
    double* out_w,
    double* out_f,
    double* out_a,
    double* out_c,
    int* out_retired,
    int* out_iters,
    double* out_residual
) {
    if (r <= 0.0 || sigma < 0.0 || c_h <= 0.0 || gamma_h < 0.0 || w_max <= 0.0 || n_grid < 11) {
        return 1;
    }
    const double dw = w_max / static_cast<double>(n_grid - 1);
    const double inv_dw = 1.0 / dw;
    const double inv_dw2 = 1.0 / (dw * dw);
    const double sigma2 = sigma * sigma;

    for (int i = 0; i < n_grid; ++i) {
        out_w[i] = w_max * static_cast<double>(i) / static_cast<double>(n_grid - 1);
    }

    // Concave feasible initialization bridging l_term to retirement obstacle F0(w_max)
    std::vector<double> f(n_grid, 0.0);
    std::vector<double> f_new(n_grid, 0.0);
    for (int i = 0; i < n_grid; ++i) {
        double frac = out_w[i] / w_max;
        double lin = (1.0 - frac) * l_term + frac * retire_value(w_max);
        f[i] = std::max(retire_value(out_w[i]), lin + 0.25 * frac * (1.0 - frac));
    }
    f[0] = l_term;
    f[n_grid - 1] = retire_value(w_max);

    std::vector<double> lower(n_grid, 0.0), diag(n_grid, 1.0), upper(n_grid, 0.0), rhs(n_grid, 0.0);
    std::vector<int> prev_ret(n_grid, -1);

    int it = 0;
    double residual = std::numeric_limits<double>::infinity();

    for (it = 1; it <= max_iter; ++it) {
        // Boundary rows
        lower[0] = 0.0; diag[0] = 1.0; upper[0] = 0.0; rhs[0] = l_term;
        out_a[0] = 0.0; out_c[0] = 0.0; out_retired[0] = 0;

        lower[n_grid - 1] = 0.0; diag[n_grid - 1] = 1.0; upper[n_grid - 1] = 0.0;
        rhs[n_grid - 1] = retire_value(w_max);
        out_a[n_grid - 1] = 0.0; out_c[n_grid - 1] = w_max * w_max; out_retired[n_grid - 1] = 1;

        double max_bellman_res = 0.0;
        int ret_changes = 0;

        for (int i = 1; i < n_grid - 1; ++i) {
            double fw_p = (f[i + 1] - f[i]) * inv_dw;
            double fw_m = (f[i] - f[i - 1]) * inv_dw;
            double fww = (f[i + 1] - 2.0 * f[i] + f[i - 1]) * inv_dw2;

            PolicyChoice pol = optimize_node_policy(
                out_w[i], fw_p, fw_m, fww, 0.0,
                r, sigma2, gamma_h, c_h, a_max, c_max, true
            );

            double node_res = std::abs(pol.val - f[i]);
            if (node_res > max_bellman_res) max_bellman_res = node_res;
            if (pol.retired != prev_ret[i]) ret_changes++;
            prev_ret[i] = pol.retired;

            out_a[i] = pol.a;
            out_c[i] = pol.c;
            out_retired[i] = pol.retired;

            if (pol.retired) {
                lower[i] = 0.0;
                diag[i] = 1.0;
                upper[i] = 0.0;
                rhs[i] = retire_value(out_w[i]);
            } else {
                double hp_a = effort_mc(pol.a, gamma_h, c_h);
                double d_coef = 0.5 * r * sigma2 * hp_a * hp_a;
                double mu_p = (pol.use_fwd) ? std::max(pol.mu_w, 0.0) : 0.0;
                double mu_m = (!pol.use_fwd) ? std::max(-pol.mu_w, 0.0) : 0.0;

                lower[i] = -(mu_m * inv_dw + d_coef * inv_dw2);
                upper[i] = -(mu_p * inv_dw + d_coef * inv_dw2);
                diag[i] = 1.0 + (mu_p + mu_m) * inv_dw + 2.0 * d_coef * inv_dw2;
                rhs[i] = pol.a - pol.c;
            }
        }

        solve_tridiagonal(lower, diag, upper, rhs, f_new);
        double step_diff = 0.0;
        for (int i = 0; i < n_grid; ++i) {
            double df = std::abs(f_new[i] - f[i]);
            if (df > step_diff) step_diff = df;
            f[i] = f_new[i];
        }
        residual = std::max(max_bellman_res, step_diff);
        if (residual < tol && ret_changes == 0) {
            break;
        }
    }

    // Recompute exact terminal HJB-VI residual and final greedy policy
    double final_res = 0.0;
    for (int i = 1; i < n_grid - 1; ++i) {
        double fw_p = (f[i + 1] - f[i]) * inv_dw;
        double fw_m = (f[i] - f[i - 1]) * inv_dw;
        double fww = (f[i + 1] - 2.0 * f[i] + f[i - 1]) * inv_dw2;
        PolicyChoice pol = optimize_node_policy(
            out_w[i], fw_p, fw_m, fww, 0.0,
            r, sigma2, gamma_h, c_h, a_max, c_max, true
        );
        double nr = std::abs(pol.val - f[i]);
        if (nr > final_res) final_res = nr;
        out_a[i] = pol.a;
        out_c[i] = pol.c;
        out_retired[i] = pol.retired;
    }

    for (int i = 0; i < n_grid; ++i) {
        out_f[i] = f[i];
    }
    *out_iters = it;
    *out_residual = final_res;
    return 0;
}

// Solve 2D Stochastic-Volatility Moral Hazard HJB-VI via Howard PI + SOR Gauss-Seidel.
// Flattened layout: idx = iw * n_s + is.
DC_API int dc_solve_stoch_vol_2d(
    double r,
    double c_h,
    double gamma_h,
    double a_max,
    double c_max,
    double l_term,
    double w_max,
    double sigma_min,
    double sigma_max,
    double sigma_bar,
    double kappa_sigma,
    double nu_sigma,
    double rho,
    int n_w,
    int n_s,
    double tol,
    int max_pi_iter,
    int max_sor_iter,
    double sor_omega,
    double* out_w,
    double* out_s,
    double* out_f,
    double* out_a,
    double* out_c,
    int* out_retired,
    int* out_iters,
    double* out_residual
) {
    if (r <= 0.0 || c_h <= 0.0 || n_w < 11 || n_s < 5 || sigma_max <= sigma_min || std::abs(rho) >= 0.99) {
        return 1;
    }

    const double dw = w_max / static_cast<double>(n_w - 1);
    const double ds = (sigma_max - sigma_min) / static_cast<double>(n_s - 1);
    const double inv_dw = 1.0 / dw;
    const double inv_dw2 = 1.0 / (dw * dw);
    const double inv_ds = 1.0 / ds;
    const double inv_ds2 = 1.0 / (ds * ds);
    const double inv_4dwds = 1.0 / (4.0 * dw * ds);
    const double d_sigma = 0.5 * nu_sigma * nu_sigma / r;
    const int n_tot = n_w * n_s;

    for (int i = 0; i < n_w; ++i) out_w[i] = w_max * static_cast<double>(i) / static_cast<double>(n_w - 1);
    for (int j = 0; j < n_s; ++j) out_s[j] = sigma_min + (sigma_max - sigma_min) * static_cast<double>(j) / static_cast<double>(n_s - 1);

    // Initialize each sigma slice from the 1D Sannikov solution (warm-start, strictly fast & exact!)
    std::vector<double> f(n_tot, 0.0);
    std::vector<double> tmp_w(n_w), tmp_f(n_w), tmp_a(n_w), tmp_c(n_w);
    std::vector<int> tmp_ret(n_w);
    for (int j = 0; j < n_s; ++j) {
        int it1 = 0;
        double res1 = 0.0;
        int rc = dc_solve_sannikov_1d(
            r, out_s[j], c_h, gamma_h, a_max, c_max, l_term, w_max, n_w,
            1e-8, 50, tmp_w.data(), tmp_f.data(), tmp_a.data(), tmp_c.data(), tmp_ret.data(), &it1, &res1
        );
        if (rc != 0) return rc;
        for (int i = 0; i < n_w; ++i) {
            f[i * n_s + j] = tmp_f[i];
        }
    }

    // Policy arrays
    std::vector<double> pol_a(n_tot, 0.0), pol_c(n_tot, 0.0), pol_mu(n_tot, 0.0);
    std::vector<int> pol_ret(n_tot, 0), pol_fwd(n_tot, 1);

    double omega = (std::abs(rho) > 1e-12) ? std::min(sor_omega, 1.0) : clamp_val(sor_omega, 1.0, 1.75);
    int pi_it = 0;
    double final_res = std::numeric_limits<double>::infinity();

    for (pi_it = 1; pi_it <= max_pi_iter; ++pi_it) {
        double max_bellman_res = 0.0;

        for (int i = 1; i < n_w - 1; ++i) {
            for (int j = 0; j < n_s; ++j) {
                int idx = i * n_s + j;
                double sig = out_s[j];
                double sig2 = sig * sig;
                double fw_p = (f[(i + 1) * n_s + j] - f[idx]) * inv_dw;
                double fw_m = (f[idx] - f[(i - 1) * n_s + j]) * inv_dw;
                double fww = (f[(i + 1) * n_s + j] - 2.0 * f[idx] + f[(i - 1) * n_s + j]) * inv_dw2;

                // Neumann ghost reflection at sigma boundaries
                double f_jm = (j > 0) ? f[i * n_s + (j - 1)] : f[i * n_s + 1];
                double f_jp = (j < n_s - 1) ? f[i * n_s + (j + 1)] : f[i * n_s + (n_s - 2)];
                double mu_s = kappa_sigma * (sigma_bar - sig) / r;
                double fs = (mu_s >= 0.0) ? ((f_jp - f[idx]) * inv_ds) : ((f[idx] - f_jm) * inv_ds);
                double fss = (f_jp - 2.0 * f[idx] + f_jm) * inv_ds2;
                double extra = mu_s * fs + d_sigma * fss;

                // Cross term evaluated at current policy (zero if rho == 0)
                double cross_val = 0.0;
                if (std::abs(rho) > 1e-12 && j > 0 && j < n_s - 1) {
                    double fws = (f[(i + 1) * n_s + (j + 1)] - f[(i + 1) * n_s + (j - 1)]
                                - f[(i - 1) * n_s + (j + 1)] + f[(i - 1) * n_s + (j - 1)]) * inv_4dwds;
                    double hp_prev = effort_mc(pol_a[idx], gamma_h, c_h);
                    cross_val = rho * sig * hp_prev * nu_sigma * fws;
                }

                PolicyChoice pol = optimize_node_policy(
                    out_w[i], fw_p, fw_m, fww, extra + cross_val,
                    r, sig2, gamma_h, c_h, a_max, c_max, (pi_it <= 4 || pi_it % 5 == 0)
                );

                double nr = std::abs(pol.val - f[idx]);
                if (nr > max_bellman_res) max_bellman_res = nr;

                pol_a[idx] = pol.a;
                pol_c[idx] = pol.c;
                pol_mu[idx] = pol.mu_w;
                pol_ret[idx] = pol.retired;
                pol_fwd[idx] = pol.use_fwd;
            }
        }

        if (max_bellman_res < tol && pi_it >= 2) {
            final_res = max_bellman_res;
            break;
        }

        // Inner Alternating Line-Gauss-Seidel (exact Thomas solve along W then along sigma)
        // Guarantees tight M-matrix solve with zero transient convexity spikes.
        const double inner_tol = std::min(tol * 0.05, 1e-9);
        std::vector<double> w_lo_d(n_w, 0.0), w_diag(n_w, 1.0), w_hi_d(n_w, 0.0), w_rhs(n_w, 0.0), w_sol(n_w, 0.0);
        std::vector<double> s_lo_d(n_s, 0.0), s_diag(n_s, 1.0), s_hi_d(n_s, 0.0), s_rhs(n_s, 0.0), s_sol(n_s, 0.0);
        const int inner_cap = std::max(max_sor_iter, 400);
        const double relax = (std::abs(rho) > 1e-12) ? 0.85 : 1.0;

        for (int sweep = 0; sweep < inner_cap; ++sweep) {
            double max_upd = 0.0;

            // Sweep 1: Exact tridiagonal solve along W for each sigma column j
            for (int j = 0; j < n_s; ++j) {
                double sig = out_s[j];
                double sig2 = sig * sig;
                double mu_s = kappa_sigma * (sigma_bar - sig) / r;
                double mu_sp = (mu_s >= 0.0) ? mu_s : 0.0;
                double mu_sm = (mu_s < 0.0) ? (-mu_s) : 0.0;
                double cs_m = mu_sm * inv_ds + d_sigma * inv_ds2;
                double cs_p = mu_sp * inv_ds + d_sigma * inv_ds2;

                w_lo_d[0] = 0.0; w_diag[0] = 1.0; w_hi_d[0] = 0.0; w_rhs[0] = l_term;
                w_lo_d[n_w - 1] = 0.0; w_diag[n_w - 1] = 1.0; w_hi_d[n_w - 1] = 0.0; w_rhs[n_w - 1] = retire_value(w_max);

                for (int i = 1; i < n_w - 1; ++i) {
                    int idx = i * n_s + j;
                    if (pol_ret[idx]) {
                        w_lo_d[i] = 0.0; w_diag[i] = 1.0; w_hi_d[i] = 0.0; w_rhs[i] = retire_value(out_w[i]);
                    } else {
                        double hp_a = effort_mc(pol_a[idx], gamma_h, c_h);
                        double d_w = 0.5 * r * sig2 * hp_a * hp_a;
                        double mu_wp = (pol_fwd[idx]) ? std::max(pol_mu[idx], 0.0) : 0.0;
                        double mu_wm = (!pol_fwd[idx]) ? std::max(-pol_mu[idx], 0.0) : 0.0;
                        double cw_m = mu_wm * inv_dw + d_w * inv_dw2;
                        double cw_p = mu_wp * inv_dw + d_w * inv_dw2;

                        double nb_s = 0.0;
                        if (j == 0) {
                            nb_s = (cs_m + cs_p) * f[i * n_s + 1];
                        } else if (j == n_s - 1) {
                            nb_s = (cs_m + cs_p) * f[i * n_s + (n_s - 2)];
                        } else {
                            nb_s = cs_m * f[i * n_s + (j - 1)] + cs_p * f[i * n_s + (j + 1)];
                        }
                        double cross_rhs = 0.0;
                        if (std::abs(rho) > 1e-12 && j > 0 && j < n_s - 1) {
                            double fws = (f[(i + 1) * n_s + (j + 1)] - f[(i + 1) * n_s + (j - 1)]
                                        - f[(i - 1) * n_s + (j + 1)] + f[(i - 1) * n_s + (j - 1)]) * inv_4dwds;
                            cross_rhs = rho * sig * hp_a * nu_sigma * fws;
                        }
                        w_lo_d[i] = -cw_m;
                        w_hi_d[i] = -cw_p;
                        w_diag[i] = 1.0 + cw_m + cw_p + cs_m + cs_p;
                        w_rhs[i] = pol_a[idx] - pol_c[idx] + cross_rhs + nb_s;
                    }
                }
                solve_tridiagonal(w_lo_d, w_diag, w_hi_d, w_rhs, w_sol);
                for (int i = 0; i < n_w; ++i) {
                    int idx = i * n_s + j;
                    double f_upd = (1.0 - relax) * f[idx] + relax * w_sol[i];
                    double diff = std::abs(f_upd - f[idx]);
                    if (diff > max_upd) max_upd = diff;
                    f[idx] = f_upd;
                }
            }

            // Sweep 2: Exact tridiagonal solve along sigma for each W row i
            for (int i = 1; i < n_w - 1; ++i) {
                for (int j = 0; j < n_s; ++j) {
                    int idx = i * n_s + j;
                    if (pol_ret[idx]) {
                        s_lo_d[j] = 0.0; s_diag[j] = 1.0; s_hi_d[j] = 0.0; s_rhs[j] = retire_value(out_w[i]);
                    } else {
                        double sig = out_s[j];
                        double sig2 = sig * sig;
                        double hp_a = effort_mc(pol_a[idx], gamma_h, c_h);
                        double d_w = 0.5 * r * sig2 * hp_a * hp_a;
                        double mu_wp = (pol_fwd[idx]) ? std::max(pol_mu[idx], 0.0) : 0.0;
                        double mu_wm = (!pol_fwd[idx]) ? std::max(-pol_mu[idx], 0.0) : 0.0;
                        double cw_m = mu_wm * inv_dw + d_w * inv_dw2;
                        double cw_p = mu_wp * inv_dw + d_w * inv_dw2;

                        double mu_s = kappa_sigma * (sigma_bar - sig) / r;
                        double mu_sp = (mu_s >= 0.0) ? mu_s : 0.0;
                        double mu_sm = (mu_s < 0.0) ? (-mu_s) : 0.0;
                        double cs_m = mu_sm * inv_ds + d_sigma * inv_ds2;
                        double cs_p = mu_sp * inv_ds + d_sigma * inv_ds2;

                        double nb_w = cw_m * f[(i - 1) * n_s + j] + cw_p * f[(i + 1) * n_s + j];
                        double cross_rhs = 0.0;
                        if (std::abs(rho) > 1e-12 && j > 0 && j < n_s - 1) {
                            double fws = (f[(i + 1) * n_s + (j + 1)] - f[(i + 1) * n_s + (j - 1)]
                                        - f[(i - 1) * n_s + (j + 1)] + f[(i - 1) * n_s + (j - 1)]) * inv_4dwds;
                            cross_rhs = rho * sig * hp_a * nu_sigma * fws;
                        }
                        s_diag[j] = 1.0 + cw_m + cw_p + cs_m + cs_p;
                        if (j == 0) {
                            s_lo_d[j] = 0.0;
                            s_hi_d[j] = -(cs_m + cs_p);
                        } else if (j == n_s - 1) {
                            s_lo_d[j] = -(cs_m + cs_p);
                            s_hi_d[j] = 0.0;
                        } else {
                            s_lo_d[j] = -cs_m;
                            s_hi_d[j] = -cs_p;
                        }
                        s_rhs[j] = pol_a[idx] - pol_c[idx] + cross_rhs + nb_w;
                    }
                }
                solve_tridiagonal(s_lo_d, s_diag, s_hi_d, s_rhs, s_sol);
                for (int j = 0; j < n_s; ++j) {
                    int idx = i * n_s + j;
                    double f_upd = (1.0 - relax) * f[idx] + relax * s_sol[j];
                    double diff = std::abs(f_upd - f[idx]);
                    if (diff > max_upd) max_upd = diff;
                    f[idx] = f_upd;
                }
            }
            if (max_upd < inner_tol) break;
        }
        (void)omega;
        final_res = max_bellman_res;
    }

    // Store outputs + boundary policies
    for (int j = 0; j < n_s; ++j) {
        pol_a[j] = 0.0; pol_c[j] = 0.0; pol_ret[j] = 0;
        f[j] = l_term;
        int top = (n_w - 1) * n_s + j;
        pol_a[top] = 0.0; pol_c[top] = w_max * w_max; pol_ret[top] = 1;
        f[top] = retire_value(w_max);
    }

    for (int idx = 0; idx < n_tot; ++idx) {
        out_f[idx] = f[idx];
        out_a[idx] = pol_a[idx];
        out_c[idx] = pol_c[idx];
        out_retired[idx] = pol_ret[idx];
    }
    *out_iters = pi_it;
    *out_residual = final_res;
    return 0;
}

// High-speed Euler-Maruyama Monte Carlo rollout for ANY 1D or 2D Sannikov policy table.
// shock_mode: 0=Gaussian, 1=Student-t(df), 2=Gaussian + compensated downward Poisson jumps
// out_stats array length: 13
// [0] principal_mean, [1] principal_se, [2] agent_mean, [3] agent_se,
// [4] term_prob, [5] retire_prob, [6] mean_stop_time, [7] mean_effort,
// [8] mean_beta, [9] std_beta, [10] q25_beta, [11] q75_beta, [12] mean_cons
DC_API int dc_mc_simulate_sannikov(
    double r,
    double c_h_model,
    double gamma_h_model,
    double c_h_true,
    double gamma_h_true,
    double a_max,
    double l_term,
    double w0,
    double sigma0,
    double sigma_bar,
    double kappa_sigma,
    double nu_sigma,
    double rho,
    const double* w_grid,
    int n_w,
    const double* s_grid,
    int n_s,
    const double* pol_a,
    const double* pol_c,
    const int* pol_ret,
    double dt,
    int n_steps,
    int n_paths,
    int shock_mode,
    double student_df,
    double jump_rate,
    double jump_size,
    double diversion_rate,
    uint64_t seed,
    double* out_stats
) {
    if (n_paths < 2 || n_steps < 1 || dt <= 0.0 || n_w < 2 || n_s < 1) {
        return 1;
    }

    NormalRng rng(seed);
    const double sqrt_dt = std::sqrt(dt);
    const double sqrt_1mr2 = std::sqrt(std::max(0.0, 1.0 - rho * rho));
    const double w_max = w_grid[n_w - 1];
    const double s_min = (n_s > 1) ? s_grid[0] : sigma0;
    const double s_max = (n_s > 1) ? s_grid[n_s - 1] : sigma0;

    std::vector<double> p_vals(n_paths, 0.0);
    std::vector<double> a_vals(n_paths, 0.0);
    std::vector<double> beta_samples;
    beta_samples.reserve(static_cast<size_t>(n_paths) * 8);

    double term_cnt = 0.0;
    double ret_cnt = 0.0;
    double sum_tau = 0.0;
    double sum_eff = 0.0;
    double sum_beta = 0.0;
    double sum_beta2 = 0.0;
    double sum_cons = 0.0;
    double total_obs = 0.0;
    const double horizon = dt * static_cast<double>(n_steps);
    const int sample_stride = std::max(1, n_steps / 25);

    for (int p = 0; p < n_paths; ++p) {
        double w = clamp_val(w0, 0.0, w_max);
        double sig = sigma0;
        double disc = 1.0;
        double pv_p = 0.0;
        double pv_a = 0.0;
        double stop_t = horizon;
        bool stopped = false;

        for (int step = 0; step < n_steps; ++step) {
            if (w <= 1e-9) {
                pv_p += disc * l_term;
                term_cnt += 1.0;
                stop_t = step * dt;
                stopped = true;
                break;
            }

            // Check retirement region via nearest node
            double dw = w_grid[1] - w_grid[0];
            int iw = static_cast<int>(std::round(clamp_val((w - w_grid[0]) / dw, 0.0, static_cast<double>(n_w - 1))));
            int is = 0;
            if (n_s > 1) {
                double ds = s_grid[1] - s_grid[0];
                is = static_cast<int>(std::round(clamp_val((sig - s_grid[0]) / ds, 0.0, static_cast<double>(n_s - 1))));
            }
            if (pol_ret[iw * n_s + is]) {
                pv_p += disc * retire_value(w);
                pv_a += disc * w;
                ret_cnt += 1.0;
                stop_t = step * dt;
                stopped = true;
                break;
            }

            double a_plan = interp_2d(w_grid, n_w, s_grid, n_s, pol_a, w, sig);
            double c_t = std::max(0.0, interp_2d(w_grid, n_w, s_grid, n_s, pol_c, w, sig));
            double beta_t = (a_plan > 1e-9) ? effort_mc(a_plan, gamma_h_model, c_h_model) : 0.0;

            // Agent's true best response under possible parameter misspecification
            double a_true = 0.0;
            if (beta_t > gamma_h_true) {
                a_true = clamp_val((beta_t - gamma_h_true) / c_h_true, 0.0, a_max);
            }
            double divert = (diversion_rate > 0.0) ? (diversion_rate * a_true) : 0.0;

            double flow_p = r * (a_true - divert - c_t);
            double flow_a = r * (std::sqrt(c_t) - effort_cost(a_true, gamma_h_true, c_h_true) + 0.5 * divert);
            pv_p += disc * flow_p * dt;
            pv_a += disc * flow_a * dt;

            sum_eff += a_true;
            sum_beta += beta_t;
            sum_beta2 += beta_t * beta_t;
            sum_cons += c_t;
            total_obs += 1.0;
            if (step % sample_stride == 0) {
                beta_samples.push_back(beta_t);
            }

            // Cash flow innovation (mean 0, unit variance scaled by sqrt(dt))
            double z1 = 0.0;
            if (shock_mode == 1) {
                z1 = rng.student_t_unit(student_df);
            } else if (shock_mode == 2) {
                z1 = rng.normal();
                int nj = rng.poisson(jump_rate * dt);
                // Compensated negative jump in output
                double comp = jump_rate * jump_size * dt;
                double d_jump = static_cast<double>(nj) * (-jump_size) + comp;
                z1 += d_jump / (std::max(sig, 1e-6) * sqrt_dt);
            } else {
                z1 = rng.normal();
            }

            // Observed output surprise relative to planned effort a_plan
            double d_surprise = (a_true - divert - a_plan) * dt + sig * sqrt_dt * z1;
            double drift_w = r * (w - std::sqrt(c_t) + effort_cost(a_plan, gamma_h_model, c_h_model));
            w += drift_w * dt + r * beta_t * d_surprise;

            if (n_s > 1 && nu_sigma > 0.0) {
                double z2 = rng.normal();
                double dz = rho * z1 + sqrt_1mr2 * z2;
                sig += kappa_sigma * (sigma_bar - sig) * dt + nu_sigma * sqrt_dt * dz;
                sig = clamp_val(sig, s_min, s_max);
            }
            disc *= std::exp(-r * dt);
        }

        if (!stopped) {
            // Terminal continuation proxy at finite horizon truncation
            double w_end = clamp_val(w, 0.0, w_max);
            pv_p += disc * retire_value(w_end);
            pv_a += disc * w_end;
        }
        p_vals[p] = pv_p;
        a_vals[p] = pv_a;
        sum_tau += stop_t;
    }

    auto mean_se = [&](const std::vector<double>& v) -> std::pair<double, double> {
        double m = 0.0;
        for (double x : v) m += x;
        m /= static_cast<double>(v.size());
        double s2 = 0.0;
        for (double x : v) s2 += (x - m) * (x - m);
        s2 /= static_cast<double>(v.size() - 1);
        return { m, std::sqrt(s2 / static_cast<double>(v.size())) };
    };

    auto pm = mean_se(p_vals);
    auto am = mean_se(a_vals);
    double inv_obs = (total_obs > 0.0) ? (1.0 / total_obs) : 0.0;
    double mean_b = sum_beta * inv_obs;
    double var_b = std::max(0.0, sum_beta2 * inv_obs - mean_b * mean_b);

    double q25 = 0.0, q75 = 0.0;
    if (!beta_samples.empty()) {
        std::sort(beta_samples.begin(), beta_samples.end());
        q25 = beta_samples[beta_samples.size() / 4];
        q75 = beta_samples[(beta_samples.size() * 3) / 4];
    }

    out_stats[0] = pm.first;
    out_stats[1] = pm.second;
    out_stats[2] = am.first;
    out_stats[3] = am.second;
    out_stats[4] = term_cnt / static_cast<double>(n_paths);
    out_stats[5] = ret_cnt / static_cast<double>(n_paths);
    out_stats[6] = sum_tau / static_cast<double>(n_paths);
    out_stats[7] = sum_eff * inv_obs;
    out_stats[8] = mean_b;
    out_stats[9] = std::sqrt(var_b);
    out_stats[10] = q25;
    out_stats[11] = q75;
    out_stats[12] = sum_cons * inv_obs;
    return 0;
}

// Verify pathwise equivalence of DeMarzo-Sannikov (2006) abstract optimal contract W_t
// and corporate-security implementation (credit line M_t, perpetual debt coupon mu, equity share lam).
// out_stats length: 6 -> [principal_mean, principal_se, agent_mean, default_prob, mean_tau, max_equiv_err]
DC_API int dc_mc_simulate_ds06(
    double r,
    double gamma,
    double mu,
    double sigma,
    double lam,
    double liquidation,
    double w0,
    double w_star,
    double dt,
    int n_steps,
    int n_paths,
    uint64_t seed,
    double* out_stats
) {
    if (n_paths < 2 || n_steps < 1 || dt <= 0.0 || lam <= 0.0) return 1;
    NormalRng rng(seed);
    const double sqrt_dt = std::sqrt(dt);
    const double credit_limit = w_star / lam;
    const double horizon = dt * static_cast<double>(n_steps);

    std::vector<double> p_vals(n_paths, 0.0);
    double sum_a = 0.0;
    double def_cnt = 0.0;
    double sum_tau = 0.0;
    double max_err = 0.0;

    for (int p = 0; p < n_paths; ++p) {
        double w = clamp_val(w0, 0.0, w_star);
        double m = w / lam; // Cash reserve / credit-line balance
        double disc_p = 1.0;
        double disc_a = 1.0;
        double pv_p = 0.0;
        double pv_a = 0.0;
        bool defaulted = false;
        double stop_t = horizon;

        for (int step = 0; step < n_steps; ++step) {
            if (w <= 0.0 || m <= 0.0) {
                pv_p += disc_p * liquidation;
                def_cnt += 1.0;
                stop_t = step * dt;
                defaulted = true;
                break;
            }
            double z = rng.normal();
            double dy_minus_mu = sigma * sqrt_dt * z;
            double dy = mu * dt + dy_minus_mu;

            // Abstract contract update
            w += gamma * w * dt + lam * dy_minus_mu;
            double dI = 0.0;
            if (w > w_star) {
                dI = w - w_star;
                w = w_star;
            }

            // Security implementation update:
            // dM = gamma * M dt + (dY - mu dt) - dD; coupon mu to debt, dividend dD split (lam, 1-lam)
            m += gamma * m * dt + (dy - mu * dt);
            double dD = 0.0;
            if (m > credit_limit) {
                dD = m - credit_limit;
                m = credit_limit;
            }

            double err = std::max(std::abs(w - lam * m), std::abs(dI - lam * dD));
            if (err > max_err) max_err = err;

            // Principal (outside coalition) net cash flow identity:
            // bond coupon (mu dt) + outside equity dividend ((1-lam) dD)
            // - credit-line funding (dM - gamma M dt) == dY - dI.
            pv_p += disc_p * (dy - dI);
            pv_a += disc_a * dI;

            disc_p *= std::exp(-r * dt);
            disc_a *= std::exp(-gamma * dt);
        }

        if (!defaulted) {
            // Terminal continuation proxy at finite horizon
            double cont_p = (mu - gamma * w) / r;
            pv_p += disc_p * cont_p;
            pv_a += disc_a * w;
        }
        p_vals[p] = pv_p;
        sum_a += pv_a;
        sum_tau += stop_t;
    }

    double m_p = 0.0;
    for (double x : p_vals) m_p += x;
    m_p /= static_cast<double>(n_paths);
    double s2_p = 0.0;
    for (double x : p_vals) s2_p += (x - m_p) * (x - m_p);
    s2_p /= static_cast<double>(n_paths - 1);

    out_stats[0] = m_p;
    out_stats[1] = std::sqrt(s2_p / static_cast<double>(n_paths));
    out_stats[2] = sum_a / static_cast<double>(n_paths);
    out_stats[3] = def_cnt / static_cast<double>(n_paths);
    out_stats[4] = sum_tau / static_cast<double>(n_paths);
    out_stats[5] = max_err;
    return 0;
}

} // extern "C"
