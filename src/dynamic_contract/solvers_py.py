"""Pure-Python reference solvers for C++17 parity verification and fallback."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded


def _retire_val(w: float) -> float:
    ww = w if w > 0.0 else 0.0
    return -ww * ww


def py_solve_ds06(
    r: float,
    gamma: float,
    mu: float,
    sigma: float,
    lam: float,
    liquidation: float,
    n_out: int = 251,
):
    """Pure-Python RK4 backward shooter + bisection for DeMarzo-Sannikov (2006)."""
    inv_half_vol2 = 2.0 / (lam * lam * sigma * sigma)
    n_shoot = 512

    def rhs(w: float, f: float, fp: float) -> float:
        return inv_half_vol2 * (r * f - gamma * w * fp - mu)

    def shoot(w_star: float, store: bool = False):
        h = -w_star / n_shoot
        w = w_star
        f = (mu - gamma * w_star) / r
        fp = -1.0
        ws = fs = fps = fpps = None
        if store:
            ws = np.empty(n_shoot + 1, dtype=np.float64)
            fs = np.empty(n_shoot + 1, dtype=np.float64)
            fps = np.empty(n_shoot + 1, dtype=np.float64)
            fpps = np.empty(n_shoot + 1, dtype=np.float64)
            ws[n_shoot] = w
            fs[n_shoot] = f
            fps[n_shoot] = fp
            fpps[n_shoot] = rhs(w, f, fp)

        for s in range(n_shoot - 1, -1, -1):
            k1f, k1p = fp, rhs(w, f, fp)
            w2 = w + 0.5 * h
            f2, p2 = f + 0.5 * h * k1f, fp + 0.5 * h * k1p
            k2f, k2p = p2, rhs(w2, f2, p2)
            f3, p3 = f + 0.5 * h * k2f, fp + 0.5 * h * k2p
            k3f, k3p = p3, rhs(w2, f3, p3)
            w4 = w + h
            f4, p4 = f + h * k3f, fp + h * k3p
            k4f, k4p = p4, rhs(w4, f4, p4)

            f += (h / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
            fp += (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            w = 0.0 if s == 0 else (w_star * s / n_shoot)
            if not (np.isfinite(f) and np.isfinite(fp)):
                return -np.inf, ws, fs, fps, fpps
            if store:
                ws[s] = w
                fs[s] = f
                fps[s] = fp
                fpps[s] = rhs(w, f, fp)
        return f, ws, fs, fps, fpps

    w_lo = 1e-6
    step = max(1e-4, 0.02 * (mu / gamma))
    w_hi = w_lo + step
    for _ in range(4000):
        f0, *_ = shoot(w_hi)
        if not np.isfinite(f0) or f0 <= liquidation:
            break
        w_lo = w_hi
        w_hi += step
        step *= 1.05

    for _ in range(80):
        w_mid = 0.5 * (w_lo + w_hi)
        f0, *_ = shoot(w_mid)
        if not np.isfinite(f0) or f0 < liquidation:
            w_hi = w_mid
        else:
            w_lo = w_mid
        if abs(w_hi - w_lo) < 1e-13 * (1.0 + w_mid):
            break

    w_star = 0.5 * (w_lo + w_hi)
    f0, ws, fs, fps, fpps = shoot(w_star, store=True)
    out_w = np.linspace(0.0, w_star, n_out)
    out_f = np.interp(out_w, ws, fs)
    out_fp = np.interp(out_w, ws, fps)
    out_fpp = np.interp(out_w, ws, fpps)
    return out_w, out_f, out_fp, out_fpp, float(w_star), float(abs(f0 - liquidation))


def _eval_best_node(
    w: float,
    fw_p: float,
    fw_m: float,
    fww: float,
    r: float,
    sigma2: float,
    gamma_h: float,
    c_h: float,
    a_max: float,
    c_max: float,
):
    best_h = -np.inf
    best_a = 0.0
    best_c = 0.0
    best_mu = 0.0
    best_fwd = 1
    s_max = float(np.sqrt(c_max))

    cands = [0.0, a_max]
    fww_eff = min(fww, -1e-6)
    for slope in (fw_p, fw_m):
        denom = c_h * (slope + r * sigma2 * c_h * fww_eff)
        if denom < -1e-12:
            a_foc = (-1.0 / denom) - (gamma_h / c_h)
            cands.append(float(np.clip(a_foc, 0.0, a_max)))
    for k in range(1, 24):
        cands.append(a_max * k / 24.0)

    for a in cands:
        ha = gamma_h * a + 0.5 * c_h * a * a
        hpa = gamma_h + c_h * a
        base = a + 0.5 * r * sigma2 * hpa * hpa * fww
        s_eq = w + ha
        if s_eq >= 0.0:
            s_opt = float(np.clip(-0.5 * fw_p, 0.0, min(s_eq, s_max)))
            c_opt = s_opt * s_opt
            mu_opt = s_eq - s_opt
            val = base - c_opt + fw_p * mu_opt
            if val > best_h:
                best_h, best_a, best_c, best_mu, best_fwd = val, a, c_opt, mu_opt, 1
        s_lo = max(s_eq, 0.0)
        if s_lo <= s_max:
            s_opt = float(np.clip(-0.5 * fw_m, s_lo, s_max))
            c_opt = s_opt * s_opt
            mu_opt = s_eq - s_opt
            val = base - c_opt + fw_m * mu_opt
            if val > best_h:
                best_h, best_a, best_c, best_mu, best_fwd = val, a, c_opt, mu_opt, 0

    f0 = _retire_val(w)
    if f0 >= best_h:
        return 0.0, w * w, 0.0, 1, 1, f0
    return best_a, best_c, best_mu, 0, best_fwd, best_h


def py_solve_sannikov_1d(
    r: float,
    sigma: float,
    c_h: float,
    gamma_h: float,
    a_max: float,
    c_max: float,
    l_term: float,
    w_max: float,
    n_grid: int,
    tol: float,
    max_iter: int,
):
    """Pure-Python reference Howard Policy-Iteration HJB-VI solver (matches C++17)."""
    w = np.linspace(0.0, w_max, n_grid)
    dw = w_max / (n_grid - 1)
    inv_dw = 1.0 / dw
    inv_dw2 = 1.0 / (dw * dw)
    sigma2 = sigma * sigma

    frac = w / w_max
    lin = (1.0 - frac) * l_term + frac * _retire_val(w_max)
    f = np.maximum(-np.square(w), lin + 0.25 * frac * (1.0 - frac))
    f[0] = l_term
    f[-1] = _retire_val(w_max)

    out_a = np.zeros(n_grid, dtype=np.float64)
    out_c = np.zeros(n_grid, dtype=np.float64)
    out_ret = np.zeros(n_grid, dtype=np.int32)
    prev_ret = np.full(n_grid, -1, dtype=np.int32)

    ab = np.zeros((3, n_grid), dtype=np.float64)
    rhs = np.zeros(n_grid, dtype=np.float64)
    residual = np.inf
    it = 0

    for it in range(1, max_iter + 1):
        ab.fill(0.0)
        ab[1, 0] = 1.0
        rhs[0] = l_term
        ab[1, -1] = 1.0
        rhs[-1] = _retire_val(w_max)
        out_a[0], out_c[0], out_ret[0] = 0.0, 0.0, 0
        out_a[-1], out_c[-1], out_ret[-1] = 0.0, w_max * w_max, 1

        max_res = 0.0
        ret_changes = 0
        for i in range(1, n_grid - 1):
            fw_p = (f[i + 1] - f[i]) * inv_dw
            fw_m = (f[i] - f[i - 1]) * inv_dw
            fww = (f[i + 1] - 2.0 * f[i] + f[i - 1]) * inv_dw2
            a, c, mu_w, ret, use_fwd, val = _eval_best_node(
                float(w[i]), fw_p, fw_m, fww, r, sigma2, gamma_h, c_h, a_max, c_max
            )
            max_res = max(max_res, abs(val - f[i]))
            if ret != prev_ret[i]:
                ret_changes += 1
            prev_ret[i] = ret
            out_a[i], out_c[i], out_ret[i] = a, c, ret
            if ret:
                ab[1, i] = 1.0
                rhs[i] = _retire_val(float(w[i]))
            else:
                hpa = gamma_h + c_h * a
                d_coef = 0.5 * r * sigma2 * hpa * hpa
                mu_p = max(mu_w, 0.0) if use_fwd else 0.0
                mu_m = max(-mu_w, 0.0) if not use_fwd else 0.0
                ab[2, i - 1] = -(mu_m * inv_dw + d_coef * inv_dw2)
                ab[0, i + 1] = -(mu_p * inv_dw + d_coef * inv_dw2)
                ab[1, i] = 1.0 + (mu_p + mu_m) * inv_dw + 2.0 * d_coef * inv_dw2
                rhs[i] = a - c

        f_new = solve_banded((1, 1), ab, rhs)
        step_diff = float(np.max(np.abs(f_new - f)))
        f = f_new
        residual = max(max_res, step_diff)
        if residual < tol and ret_changes == 0:
            break

    final_res = 0.0
    for i in range(1, n_grid - 1):
        fw_p = (f[i + 1] - f[i]) * inv_dw
        fw_m = (f[i] - f[i - 1]) * inv_dw
        fww = (f[i + 1] - 2.0 * f[i] + f[i - 1]) * inv_dw2
        a, c, _, ret, _, val = _eval_best_node(
            float(w[i]), fw_p, fw_m, fww, r, sigma2, gamma_h, c_h, a_max, c_max
        )
        final_res = max(final_res, abs(val - f[i]))
        out_a[i], out_c[i], out_ret[i] = a, c, ret

    return w, f, out_a, out_c, out_ret, it, float(final_res)
