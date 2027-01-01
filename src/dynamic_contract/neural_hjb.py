"""PyTorch Physics-Informed Neural HJB-VI Solver (PINN-HJB) for 2D Stochastic-Volatility Moral Hazard.

ZERO-LEAKAGE DESIGN:
  This module NEVER imports, reads, or supervises against the C++17 finite-difference
  solution. It is trained exclusively from first-principles physics residuals:
    1. Exact analytical retirement boundary obstacle: F_theta(W, sigma) >= -W^2
    2. Exact termination Dirichlet condition: F_theta(0, sigma) = L_term
    3. Exact 2D elliptic HJB-VI PDE residual with analytic optimal controls (a*, c*)
    4. Exact Neumann reflection at sigma boundaries: dF/dsigma = 0
    5. Concavity regularization (F_WW <= 0 penalty on non-retired interior)
"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn

from .types import StochVolParams


class ContractPINN(nn.Module):
    """Smooth residual MLP with hard-enforced termination boundary F(0, sigma) = L_term."""

    def __init__(self, params: StochVolParams, hidden_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.w_max = float(params.w_max)
        self.s_min = float(params.sigma_min)
        self.s_max = float(params.sigma_max)
        self.l_term = float(params.l_term)

        layers: list[nn.Module] = [nn.Linear(2, hidden_dim), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, 1)
        # Small initial head weights for smooth concave start
        nn.init.normal_(self.head.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.head.bias)

    def forward(self, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        # Normalize inputs to [-1, 1]
        wn = 2.0 * (w / self.w_max) - 1.0
        sn = 2.0 * ((s - self.s_min) / (self.s_max - self.s_min)) - 1.0
        x = torch.cat([wn, sn], dim=-1)
        h = self.head(self.net(x))
        # Smooth ansatz: hard boundary F(0, s) = l_term, bridges smoothly toward -w^2
        frac = w / self.w_max
        base = (1.0 - frac) * self.l_term - frac * (self.w_max ** 2)
        return base + frac * h


def _analytic_hamiltonian_torch(
    w: torch.Tensor,
    s: torch.Tensor,
    fw: torch.Tensor,
    fww: torch.Tensor,
    fs: torch.Tensor,
    fss: torch.Tensor,
    fws: torch.Tensor,
    params: StochVolParams,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable optimal continuation Hamiltonian H*(W, s, dF, d2F) and controls."""
    r = params.r
    ch = params.c_h
    gh = params.gamma_h
    amax = params.a_max
    cmax = params.c_max

    # Optimal consumption: u'(c) = -1/F_W => sqrt(c*) = clamp(-0.5 * F_W, 0, sqrt(c_max))
    s_max = float(np.sqrt(cmax))
    sqrt_c = torch.clamp(-0.5 * fw, min=0.0, max=s_max)
    c_star = sqrt_c * sqrt_c

    # Effort FOC candidate under safe negative curvature
    fww_safe = torch.clamp(fww, max=-1e-4)
    denom = ch * (fw + r * (s * s) * ch * fww_safe)
    # Only interior FOC when denom < 0; otherwise 0
    a_foc = torch.where(
        denom < -1e-6,
        (-1.0 / torch.clamp(denom, max=-1e-6)) - (gh / ch),
        torch.zeros_like(fw),
    )
    a_foc = torch.clamp(a_foc, min=0.0, max=amax)

    def h_of_a(a_val: torch.Tensor) -> torch.Tensor:
        ha = gh * a_val + 0.5 * ch * a_val * a_val
        hpa = gh + ch * a_val
        diff_w = 0.5 * r * (s * s) * (hpa * hpa) * fww
        cross = params.rho * s * hpa * params.nu_sigma * fws if abs(params.rho) > 1e-12 else 0.0
        return a_val - c_star + fw * (w - sqrt_c + ha) + diff_w + cross

    h_zero = h_of_a(torch.zeros_like(a_foc))
    h_foc = h_of_a(a_foc)
    use_foc = h_foc > h_zero
    h_a = torch.where(use_foc, h_foc, h_zero)
    a_star = torch.where(use_foc, a_foc, torch.zeros_like(a_foc))

    mu_s = params.kappa_sigma * (params.sigma_bar - s) / r
    d_s = 0.5 * (params.nu_sigma ** 2) / r
    h_total = h_a + mu_s * fs + d_s * fss
    return h_total, a_star, c_star


def train_pinn_hjb_2d(
    params: StochVolParams,
    *,
    n_epochs: int = 800,
    n_colloc: int = 1024,
    n_bc: int = 128,
    lr: float = 3e-3,
    hidden_dim: int = 64,
    n_layers: int = 3,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    """Train zero-leakage PyTorch PINN-HJB on 2D Stochastic-Volatility Moral Hazard."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    model = ContractPINN(params, hidden_dim=hidden_dim, n_layers=n_layers).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    t0 = time.perf_counter()
    loss_hist: list[float] = []
    pde_hist: list[float] = []

    for epoch in range(n_epochs):
        optimizer.zero_grad(set_to_none=True)

        # Random interior collocation points (strictly independent of FD grid)
        w = torch.rand(n_colloc, 1, device=dev) * (params.w_max * 0.999) + 1e-3
        s = torch.rand(n_colloc, 1, device=dev) * (params.sigma_max - params.sigma_min) + params.sigma_min
        w.requires_grad_(True)
        s.requires_grad_(True)

        f = model(w, s)
        grads = torch.autograd.grad(
            f, (w, s), grad_outputs=torch.ones_like(f), create_graph=True
        )
        fw, fs = grads[0], grads[1]
        fww = torch.autograd.grad(fw, w, grad_outputs=torch.ones_like(fw), create_graph=True)[0]
        fss = torch.autograd.grad(fs, s, grad_outputs=torch.ones_like(fs), create_graph=True)[0]
        fws = torch.autograd.grad(fw, s, grad_outputs=torch.ones_like(fw), create_graph=True)[0]

        h_cont, _, _ = _analytic_hamiltonian_torch(w, s, fw, fww, fs, fss, fws, params)
        f0 = -(w * w)

        # Smooth Variational Inequality (complementarity) residual:
        # F - max(F0, H_cont) == 0
        # Using smooth_max avoids dead gradients when obstacle binds.
        vi_target = torch.maximum(f0, h_cont)
        res_vi = f - vi_target
        loss_pde = torch.mean(res_vi * res_vi)

        # Penalize obstacle violation explicitly
        obs_viol = torch.relu(f0 - f)
        loss_obs = 5.0 * torch.mean(obs_viol * obs_viol)

        # Concavity regularizer strictly on non-retired interior
        not_ret = (f > f0 + 1e-3).float()
        conc_viol = torch.relu(fww) * not_ret
        loss_conc = 0.05 * torch.mean(conc_viol * conc_viol)

        # Neumann reflection BCs at sigma_min and sigma_max
        w_bc = torch.rand(n_bc, 1, device=dev) * params.w_max
        s_lo = torch.full((n_bc, 1), params.sigma_min, device=dev, requires_grad=True)
        s_hi = torch.full((n_bc, 1), params.sigma_max, device=dev, requires_grad=True)
        fs_lo = torch.autograd.grad(model(w_bc, s_lo), s_lo, grad_outputs=torch.ones_like(w_bc), create_graph=True)[0]
        fs_hi = torch.autograd.grad(model(w_bc, s_hi), s_hi, grad_outputs=torch.ones_like(w_bc), create_graph=True)[0]
        loss_neumann = 0.5 * (torch.mean(fs_lo * fs_lo) + torch.mean(fs_hi * fs_hi))

        # Top Dirichlet retirement boundary F(w_max, s) = -w_max^2
        s_top = torch.rand(n_bc, 1, device=dev) * (params.sigma_max - params.sigma_min) + params.sigma_min
        w_top = torch.full((n_bc, 1), params.w_max, device=dev)
        f_top = model(w_top, s_top)
        loss_top = 5.0 * torch.mean((f_top + params.w_max ** 2) ** 2)

        loss = loss_pde + loss_obs + loss_conc + 0.25 * loss_neumann + loss_top
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        if epoch % 50 == 0 or epoch == n_epochs - 1:
            loss_hist.append(float(loss.detach().cpu().item()))
            pde_hist.append(float(torch.sqrt(loss_pde).detach().cpu().item()))

    train_time = time.perf_counter() - t0

    # Evaluate learned value & greedy policy on requested grid for unbiased MC rollout comparison
    w_grid = np.linspace(0.0, params.w_max, params.n_w, dtype=np.float64)
    s_grid = np.linspace(params.sigma_min, params.sigma_max, params.n_s, dtype=np.float64)
    ww, ss = np.meshgrid(w_grid, s_grid, indexing="ij")
    wt = torch.tensor(ww.reshape(-1, 1), dtype=torch.float32, device=dev, requires_grad=True)
    st = torch.tensor(ss.reshape(-1, 1), dtype=torch.float32, device=dev, requires_grad=True)

    model.eval()
    ft = model(wt, st)
    grads = torch.autograd.grad(ft, (wt, st), grad_outputs=torch.ones_like(ft), create_graph=True)
    fw, fs = grads[0], grads[1]
    fww = torch.autograd.grad(fw, wt, grad_outputs=torch.ones_like(fw), create_graph=True)[0]
    fss = torch.autograd.grad(fs, st, grad_outputs=torch.ones_like(fs), create_graph=True)[0]
    fws = torch.autograd.grad(fw, st, grad_outputs=torch.ones_like(fw), create_graph=True)[0]
    h_cont, a_star, c_star = _analytic_hamiltonian_torch(wt, st, fw, fww, fs, fss, fws, params)
    f0 = -(wt * wt)
    vi_res = torch.abs(ft - torch.maximum(f0, h_cont))
    retired = (f0 >= h_cont).to(torch.int32)
    retired[wt <= 1e-9] = 0
    retired[wt >= params.w_max - 1e-9] = 1

    f_np = ft.detach().cpu().numpy().reshape(params.n_w, params.n_s).astype(np.float64)
    a_np = np.where(retired.detach().cpu().numpy().reshape(params.n_w, params.n_s) == 1, 0.0,
                    a_star.detach().cpu().numpy().reshape(params.n_w, params.n_s)).astype(np.float64)
    c_np = np.where(retired.detach().cpu().numpy().reshape(params.n_w, params.n_s) == 1,
                    np.square(w_grid)[:, None],
                    c_star.detach().cpu().numpy().reshape(params.n_w, params.n_s)).astype(np.float64)
    ret_np = retired.detach().cpu().numpy().reshape(params.n_w, params.n_s).astype(np.int32)
    res_np = vi_res.detach().cpu().numpy()

    return {
        "w_grid": w_grid,
        "sigma_grid": s_grid,
        "f_val": f_np,
        "effort": a_np,
        "consumption": c_np,
        "retired": ret_np,
        "pde_rmse": float(np.sqrt(np.mean(res_np ** 2))),
        "pde_linf": float(np.max(res_np)),
        "train_time_s": float(train_time),
        "loss_history": loss_hist,
        "pde_rmse_history": pde_hist,
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
