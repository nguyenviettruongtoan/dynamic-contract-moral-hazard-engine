"""Zero-leakage and physics-residual tests for the PyTorch PINN-HJB 2D solver."""

import ast
from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamic_contract.neural_hjb import train_pinn_hjb_2d
from dynamic_contract.types import StochVolParams


def test_pinn_source_has_no_fd_solver_imports():
    """Audit AST of neural_hjb.py to guarantee zero supervised leakage from FD solvers."""
    path = Path(__file__).resolve().parents[1] / "src" / "dynamic_contract" / "neural_hjb.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden = {"solvers", "solvers_py", "_cpp_bridge", "solve_stoch_vol_2d", "solve_sannikov_1d"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[-1] not in forbidden, f"Forbidden import: {node.module}"
            for alias in node.names:
                assert alias.name not in forbidden, f"Forbidden symbol import: {alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[-1] not in forbidden, f"Forbidden import: {alias.name}"


def test_pinn_trains_finite_and_respects_boundaries():
    params = StochVolParams(
        r=0.10, c_h=1.0, gamma_h=0.40, w_max=1.4,
        sigma_min=0.5, sigma_max=1.5, sigma_bar=1.0,
        kappa_sigma=0.5, nu_sigma=0.2, rho=0.0,
        n_w=41, n_s=11,
    )
    out = train_pinn_hjb_2d(params, n_epochs=150, n_colloc=256, n_bc=32, hidden_dim=32, n_layers=2, seed=7)
    assert out["f_val"].shape == (41, 11)
    assert np.all(np.isfinite(out["f_val"]))
    assert np.all(np.isfinite(out["effort"]))
    assert np.all(np.isfinite(out["consumption"]))
    # Hard boundary condition F(0, sigma) == l_term
    assert np.max(np.abs(out["f_val"][0, :] - params.l_term)) < 1e-6
    # Loss must strictly decrease from epoch 0 to end
    assert out["loss_history"][-1] < out["loss_history"][0]
    assert out["pde_rmse"] < 1.0
