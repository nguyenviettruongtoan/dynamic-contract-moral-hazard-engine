"""Master experiment runner: executes Experiments 1-4 and renders all figures + dashboard."""

from __future__ import annotations

import time

from experiments.exp_benchmarks_and_cpp import run_exp1
from experiments.exp_baselines_ablation import run_exp2
from experiments.exp_smm_recovery import run_exp3
from experiments.exp_2d_pinn_and_stress import run_exp4
from experiments.render_artifacts import render_all


def main() -> None:
    t0 = time.perf_counter()
    run_exp1()
    run_exp2()
    run_exp3()
    run_exp4()
    render_all()
    print(f"[run_all] Full pipeline completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
